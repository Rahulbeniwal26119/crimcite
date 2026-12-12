"""Level 1 of the eval: does search bring back the right judgment, and the passage that answers?

Usage (from the repo root, with Qdrant running: docker compose up -d):
    uv run --env-file .env python -m evals.run

Search only, no Claude: it costs nothing and takes seconds, so run it after every change to
chunking, embedding or search. Only the answerable questions count here: the unanswerable
ones have no gold judgment to find.
"""

import argparse
import sys
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from qdrant_client.http.exceptions import ResponseHandlingException

import config
from evals.check import normalise
from evals.schema import QUESTIONS_PATH, EvalQuestion, QuestionFileError, load_questions
from ingest.embed import COLLECTION, connect, load_model
from retrieve.search import Hit, search

SEEN_K = 5  # passages Claude sees (cli.py ask's default -k): hit@5 is the number that matters
# Gold in the top 50 but not the top 5: a reranker could fix it. Not in the top 50: it can't.
DEEP_K = 50

Rank = int | None  # position from 1; None when it did not come back at all
SearchFn = Callable[[str, int], list[Hit]]  # (question, k) -> hits, best first


# ------------------------------------------------------------------ one question


def gold_rank(hits: Sequence[Hit], gold_doc_ids: Sequence[str]) -> Rank:
    """Rank of the first hit from a gold judgment.

    Counted over chunks, not distinct judgments: Claude sees the top chunks, so a wrong
    judgment filling ranks 1-3 really does push the gold one down to 4.
    """
    for rank, hit in enumerate(hits, 1):
        if hit.chunk.doc_id in gold_doc_ids:
            return rank
    return None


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


def mrr(ranks: Sequence[Rank]) -> float:
    """Mean reciprocal rank: 1 for rank 1, 0.5 for rank 2, ... and 0 when not found."""
    if not ranks:
        raise ValueError("no ranks to average")
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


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


# ------------------------------------------------------------------ cli


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args(argv)
    try:
        questions = load_questions(args.questions)
    except QuestionFileError as error:
        return fail(str(error))

    # When Qdrant is down its client warns about versions; the message below says it plainly.
    warnings.filterwarnings("ignore", "Failed to obtain server version")
    try:
        qdrant = connect()
        if not qdrant.collection_exists(COLLECTION):  # checked first: loading the model is slow
            return fail(f"Qdrant has no {COLLECTION!r} collection. Fill it: python -m ingest.embed")
        print("Loading the search model...", file=sys.stderr)
        load_model()
        results = rank_all(questions, lambda question, k: search(qdrant, question, k))
    except ResponseHandlingException:
        return fail(f"Can't reach Qdrant at {config.QDRANT_URL}. Start it: docker compose up -d")
    print(format_report(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
