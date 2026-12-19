"""Check evals/questions.jsonl against the library, and show the source behind a gold answer.

Usage (from the repo root; needs data/chunks/chunks_bge_m3.jsonl from `python -m ingest.chunk`):
    uv run python -m evals.check              # every check, then where each evidence quote is
    uv run python -m evals.check --show q004  # one question with the passage that backs it

evals/schema.py checks each record on its own. This adds the checks that need the library:
the gold doc ids exist, each evidence quote is in a gold judgment, ids are unique, and the
set has the planned 40 answerable and 10 unanswerable questions.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from config import default_pipeline
from evals.schema import QUESTIONS_PATH, EvalQuestion, QuestionFileError, load_questions
from ingest.chunk import chunks_path
from ingest.fetch import MANIFEST_PATH, load_manifest

ANSWERABLE_COUNT = 40
UNANSWERABLE_COUNT = 10
CONTEXT_CHARS = 500  # shown on each side of the evidence by --show


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    doc_id: str
    section: str  # "headnote" (the editors' summary) or "judgment" (the court's words)
    text: str  # whitespace already collapsed


def normalise(text: str) -> str:
    """Collapse every run of whitespace: PDF line breaks fall in the middle of sentences."""
    return re.sub(r"\s+", " ", text).strip()


def load_passages(path: Path | None = None) -> dict[str, list[Passage]]:
    """Every chunk, grouped by judgment; by default the chunks cli.py serves."""
    path = path or chunks_path(default_pipeline())
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `uv run python -m ingest.chunk` first")
    by_doc: dict[str, list[Passage]] = defaultdict(list)
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            chunk = json.loads(line)
            by_doc[chunk["doc_id"]].append(
                Passage(chunk["id"], chunk["doc_id"], chunk["section"], normalise(chunk["text"]))
            )
    return dict(by_doc)


def find_evidence(question: EvalQuestion, by_doc: dict[str, list[Passage]]) -> list[Passage]:
    """The chunks of the gold judgments that contain the evidence quote.

    Chunks overlap by 100 tokens, so a short quote fits whole inside at least one of them.
    """
    if question.evidence is None:
        return []
    quote = normalise(question.evidence)
    return [
        passage
        for doc_id in question.gold_doc_ids
        for passage in by_doc.get(doc_id, [])
        if quote in passage.text
    ]


def find_problems(
    questions: list[EvalQuestion], library: set[str], by_doc: dict[str, list[Passage]]
) -> list[str]:
    problems = []
    for qid, count in Counter(q.id for q in questions).items():
        if count > 1:
            problems.append(f"{qid}: id used {count} times")
    answerable = sum(q.answerable for q in questions)
    if answerable != ANSWERABLE_COUNT:
        problems.append(f"{answerable} answerable questions, expected {ANSWERABLE_COUNT}")
    if len(questions) - answerable != UNANSWERABLE_COUNT:
        problems.append(
            f"{len(questions) - answerable} unanswerable questions, expected {UNANSWERABLE_COUNT}"
        )
    for question in questions:
        unknown = [doc_id for doc_id in question.gold_doc_ids if doc_id not in library]
        if unknown:
            problems.append(f"{question.id}: not in the library: {', '.join(unknown)}")
        elif question.answerable and not find_evidence(question, by_doc):
            gold = ", ".join(question.gold_doc_ids)
            problems.append(f"{question.id}: evidence not found in {gold}")
    return problems


def also_found_in(question: EvalQuestion, by_doc: dict[str, list[Passage]]) -> list[str]:
    """Other judgments that contain the same quote: a hint that a gold doc may be missing."""
    if question.evidence is None:
        return []
    quote = normalise(question.evidence)
    return sorted(
        doc_id
        for doc_id, passages in by_doc.items()
        if doc_id not in question.gold_doc_ids and any(quote in p.text for p in passages)
    )


def print_coverage(questions: list[EvalQuestion], by_doc: dict[str, list[Passage]]) -> None:
    kinds = Counter(q.kind.value for q in questions)
    print("By kind: " + ", ".join(f"{kind} {count}" for kind, count in kinds.items()))
    gold_docs = {doc_id for q in questions for doc_id in q.gold_doc_ids}
    print(f"Gold judgments: {len(gold_docs)} of {len(by_doc)} in the library\n")

    sections = Counter()
    for question in questions:
        if not question.answerable:
            continue
        found = find_evidence(question, by_doc)
        sections["judgment" if any(p.section == "judgment" for p in found) else "headnote"] += 1
        chunk_ids = ", ".join(p.chunk_id for p in found)
        print(f"{question.id}  {question.kind.value:<12}  {chunk_ids}")
        if others := also_found_in(question, by_doc):
            print(f"      the same quote is also in {', '.join(others)}")
    print(
        f"\nEvidence in the court's own words: {sections['judgment']}; "
        f"only in the editors' headnote: {sections['headnote']}"
    )


def show(question: EvalQuestion, by_doc: dict[str, list[Passage]]) -> None:
    """Everything a reviewer needs to judge one gold answer."""
    print(f"{question.id} ({question.kind.value}): {question.question}\n")
    if question.notes:
        print(f"Notes: {question.notes}\n")
    if not question.answerable:
        print("Unanswerable: no gold answer.")
        return
    print(f"Gold answer: {question.gold_answer}\n")
    found = find_evidence(question, by_doc)
    if not found:
        print("Evidence NOT found in the gold judgments.")
        return
    passage = found[0]
    quote = normalise(question.evidence or "")
    start = passage.text.index(quote)
    before = passage.text[max(0, start - CONTEXT_CHARS) : start]
    after = passage.text[start + len(quote) : start + len(quote) + CONTEXT_CHARS]
    print(f"Evidence, in {passage.chunk_id} ({passage.section}):\n")
    print(f"...{before}>>>{quote}<<<{after}...")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", metavar="ID", help="show one question and its source passage")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args(argv)

    try:
        questions = load_questions(args.questions)
        by_doc = load_passages()
    except (QuestionFileError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.show:
        matches = [q for q in questions if q.id == args.show]
        if not matches:
            print(f"no question with id {args.show!r}", file=sys.stderr)
            return 1
        show(matches[0], by_doc)
        return 0

    library = {doc["id"] for doc in load_manifest(MANIFEST_PATH)["documents"]}
    problems = find_problems(questions, library, by_doc)
    print_coverage(questions, by_doc)
    if problems:
        print(f"\n{len(problems)} problem(s):", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"\nAll {len(questions)} questions pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
