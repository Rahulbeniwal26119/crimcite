"""Level 1 of the eval: does search bring back the right judgment, and the passage that answers?

Usage (from the repo root, with Qdrant running: docker compose up -d):
    uv run --env-file .env python -m evals.run                  # print the report
    uv run --env-file .env python -m evals.run --save dense     # also write results/dense.json
    uv run python -m evals.run --compare dense hybrid           # two saved runs, no Qdrant
    uv run python -m evals.run --config evals/configs/other.yaml --save other

Search only, no Claude: it costs nothing and takes seconds, so run it after every change to
chunking, embedding or search. Only the answerable questions count here: the unanswerable
ones have no gold judgment to find.

--save keeps each question's ranks, so a later run can be compared question by question, not
only by totals. With 40 questions one question is 2.5 points of hit@5, so --compare lists the
questions that moved and gives McNemar's exact test on the hit@5 gained and lost.
"""

import argparse
import json
import sys
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import comb
from pathlib import Path

from qdrant_client.http.exceptions import ResponseHandlingException

import config
from config import DEFAULT_PIPELINE, PipelineConfig
from evals.check import normalise
from evals.metrics import first_gold_rank, mrr
from evals.schema import QUESTIONS_PATH, EvalQuestion, load_questions
from ingest.embed import connect, embed_texts, load_model
from retrieve.search import Hit, search

SEEN_K = 5  # passages Claude sees (cli.py ask's default -k): hit@5 is the number that matters
# Gold in the top 50 but not the top 5: a reranker could fix it. Not in the top 50: it can't.
DEEP_K = 50
RESULTS_DIR = Path(__file__).resolve().parent / "results"

Rank = int | None  # position from 1; None when it did not come back at all
SearchFn = Callable[[str, int], list[Hit]]  # (question, k) -> hits, best first


# ------------------------------------------------------------------ one question


def gold_rank(hits: Sequence[Hit], gold_doc_ids: Sequence[str]) -> Rank:
    """Rank of the first hit from a gold judgment, counted over chunks."""
    return first_gold_rank([hit.chunk.doc_id for hit in hits], gold_doc_ids)


def evidence_rank(hits: Sequence[Hit], evidence: str) -> Rank:
    """Rank of the first hit that holds the evidence quote: the passage, not just its judgment."""
    quote = normalise(evidence)
    for rank, hit in enumerate(hits, 1):
        if quote in normalise(hit.chunk.text):
            return rank
    return None


@dataclass(frozen=True)
class Result:
    question: EvalQuestion
    gold: Rank
    evidence: Rank


def rank_all(questions: Sequence[EvalQuestion], search_fn: SearchFn) -> list[Result]:
    """Search once per answerable question, DEEP_K deep; every metric comes from the ranks."""
    results = []
    for question in questions:
        if not question.answerable:
            continue
        assert question.evidence is not None  # the schema requires it when answerable
        hits = search_fn(question.question, DEEP_K)
        results.append(
            Result(
                question,
                gold=gold_rank(hits, question.gold_doc_ids),
                evidence=evidence_rank(hits, question.evidence),
            )
        )
    return results


# ------------------------------------------------------------------ all questions


def hits_within(ranks: Sequence[Rank], k: int) -> int:
    """How many questions found it in the top k."""
    return sum(rank is not None and rank <= k for rank in ranks)


def show_rank(rank: Rank) -> str:
    return "-" if rank is None else str(rank)


def format_report(results: Sequence[Result]) -> str:
    n = len(results)
    lines = [f"Search on {n} answerable questions (Claude sees the top {SEEN_K}).", ""]
    lines.append(f"{'':<18}{'hit@' + str(SEEN_K):>8}{'hit@' + str(DEEP_K):>9}{'MRR':>7}")
    for label, ranks in [
        ("gold judgment", [r.gold for r in results]),
        ("evidence passage", [r.evidence for r in results]),
    ]:
        seen, deep = hits_within(ranks, SEEN_K), hits_within(ranks, DEEP_K)
        lines.append(f"{label:<18}{f'{seen}/{n}':>8}{f'{deep}/{n}':>9}{mrr(ranks):>7.2f}")

    by_kind: dict[str, list[Rank]] = defaultdict(list)
    for result in results:
        by_kind[result.question.kind.value].append(result.gold)
    lines += ["", f"Gold judgment in the top {SEEN_K}, by kind:"]
    for kind, ranks in by_kind.items():
        lines.append(f"  {kind:<14}{hits_within(ranks, SEEN_K)}/{len(ranks)}")

    misses = [r for r in results if r.gold is None or r.gold > SEEN_K]
    lines += ["", f"Gold judgment not in the top {SEEN_K}: {len(misses)}"]
    for r in misses:
        question = r.question.question
        short = question if len(question) <= 70 else question[:67] + "..."
        lines.append(
            f"  {r.question.id}  gold {show_rank(r.gold):>2}  evidence {show_rank(r.evidence):>2}"
            f"  {short}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ saved runs


def to_record(results: Sequence[Result], name: str, pipeline: PipelineConfig | None = None) -> dict:
    """A run as JSON: when, with which pipeline, the totals, and each question's ranks."""
    n = len(results)
    summary = {}
    for label, ranks in [
        ("gold", [r.gold for r in results]),
        ("evidence", [r.evidence for r in results]),
    ]:
        summary[label] = {
            f"hit@{SEEN_K}": hits_within(ranks, SEEN_K),
            f"hit@{DEEP_K}": hits_within(ranks, DEEP_K),
            "mrr": round(mrr(ranks), 4),
        }
    return {
        "name": name,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **({"pipeline": pipeline.model_dump()} if pipeline else {}),
        "n": n,
        "summary": summary,
        "questions": [
            {
                "id": r.question.id,
                "kind": r.question.kind.value,
                # Kept so --compare can tell when an id was reused for a different question.
                "question": r.question.question,
                "gold": r.gold,
                "evidence": r.evidence,
            }
            for r in results
        ],
    }


def mcnemar_p(lost: int, gained: int) -> float:
    """Exact two-sided McNemar p-value from the questions that changed outcome."""
    n = lost + gained
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(lost, gained) + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Comparison:
    changed: list[dict]  # questions whose gold or evidence rank moved
    gained: int  # gold judgment now in the top SEEN_K, and was not before
    lost: int
    p: float


def compare(before: Sequence[dict], after: Sequence[dict]) -> Comparison:
    """Match two runs' questions by id; refuse unless both ran on the same questions."""
    old = {q["id"]: q for q in before}
    new = {q["id"]: q for q in after}
    if old.keys() != new.keys():
        raise ValueError("the two runs scored different questions; rerun both on the same set")
    reworded = sorted(qid for qid in old if old[qid]["question"] != new[qid]["question"])
    if reworded:
        raise ValueError(f"same id, different question: {', '.join(reworded)}; rerun both")

    def seen(rank: Rank) -> bool:
        return rank is not None and rank <= SEEN_K

    changed = [
        {
            "id": qid,
            "kind": new[qid]["kind"],
            "gold": (old[qid]["gold"], new[qid]["gold"]),
            "evidence": (old[qid]["evidence"], new[qid]["evidence"]),
        }
        for qid in sorted(old)
        if (old[qid]["gold"], old[qid]["evidence"]) != (new[qid]["gold"], new[qid]["evidence"])
    ]
    gained = sum(seen(c["gold"][1]) and not seen(c["gold"][0]) for c in changed)
    lost = sum(seen(c["gold"][0]) and not seen(c["gold"][1]) for c in changed)
    return Comparison(changed, gained, lost, mcnemar_p(lost, gained))


def format_comparison(before: dict, after: dict) -> str:
    result = compare(before["questions"], after["questions"])
    n = before["n"]
    lines = [f"{'gold judgment':<24}{'hit@' + str(SEEN_K):>8}{'hit@' + str(DEEP_K):>9}{'MRR':>7}"]
    for run in (before, after):
        totals = run["summary"]["gold"]
        seen, deep = totals[f"hit@{SEEN_K}"], totals[f"hit@{DEEP_K}"]
        lines.append(f"{run['name']:<24}{f'{seen}/{n}':>8}{f'{deep}/{n}':>9}{totals['mrr']:>7.2f}")

    def moved(pair: tuple[Rank, Rank]) -> str:
        return f"{show_rank(pair[0]):>2} -> {show_rank(pair[1]):<2}"

    lines += ["", f"{len(result.changed)} question(s) moved:"]
    for c in result.changed:
        lines.append(
            f"  {c['id']}  {c['kind']:<14}gold {moved(c['gold'])}  evidence {moved(c['evidence'])}"
        )
    lines += [
        "",
        f"Gold judgment in the top {SEEN_K}: {result.gained} gained, {result.lost} lost "
        f"(McNemar exact p = {result.p:.3f}; below 0.05 is unlikely to be noise)",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ cli


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_PIPELINE, help="pipeline YAML")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument(
        "--save",
        metavar="NAME",
        help=f"also write each question's ranks to {RESULTS_DIR.name}/NAME.json",
    )
    parser.add_argument(
        "--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare two saved runs and exit"
    )
    args = parser.parse_args(argv)

    if args.compare:
        runs = []
        for name in args.compare:
            path = RESULTS_DIR / f"{name}.json"
            if not path.exists():
                return fail(f"No saved run {path}. Make it: python -m evals.run --save {name}")
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        try:
            print(format_comparison(*runs))
        except ValueError as error:
            return fail(str(error))
        return 0

    try:
        pipeline = PipelineConfig.from_yaml(args.config)
        questions = load_questions(args.questions)
    except ValueError as error:  # a bad config, or a QuestionFileError
        return fail(str(error))

    # When Qdrant is down its client warns about versions; the message below says it plainly.
    warnings.filterwarnings("ignore", "Failed to obtain server version")
    try:
        qdrant = connect()
        collection = pipeline.collection
        if not qdrant.collection_exists(collection):  # checked first: loading the model is slow
            return fail(f"Qdrant has no {collection!r} collection. Fill it: python -m ingest.embed")
        print("Loading the search model...", file=sys.stderr)
        load_model(pipeline.embedder)

        def embed(texts: list[str]):
            return embed_texts(texts, pipeline.embedder)

        results = rank_all(
            questions,
            lambda question, k: search(qdrant, question, k, embed, collection),
        )
    except ResponseHandlingException:
        return fail(f"Can't reach Qdrant at {config.QDRANT_URL}. Start it: docker compose up -d")
    print(format_report(results))
    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{args.save}.json"
        record = to_record(results, args.save, pipeline)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
