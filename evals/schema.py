"""One eval question, as stored in evals/questions.jsonl (one JSON object per line).

The model checks each record on its own: field types, formats, and that the fields agree
with `answerable`. Checks that need the library (the doc ids exist, the evidence quote is
in the gold judgment, the 40/10 split) are in evals/check.py.
"""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError, model_validator

QUESTIONS_PATH = Path(__file__).with_name("questions.jsonl")


class Kind(StrEnum):
    # Answerable: the library holds the answer.
    LEGAL_RULE = "legal_rule"  # what the law is
    CASE_OUTCOME = "case_outcome"  # what happened in a case described by its facts
    PROCEDURE = "procedure"  # deadlines, appeals, bail, notices
    CASE_NAME = "case_name"  # a case looked up by its parties' names
    CITATION = "citation"  # a case looked up by its S.C.R. or INSC citation
    HINDI = "hindi"  # asked in Hindi
    # Unanswerable: a correct answer says the judgments do not cover it.
    NOT_IN_LIBRARY = "not_in_library"  # criminal law, but no judgment here covers it
    FALSE_PREMISE = "false_premise"  # assumes a ruling that was never made
    STATUTE_TEXT = "statute_text"  # needs the statute itself, which no judgment quotes
    OUTSIDE_CRIMINAL_LAW = "outside_criminal_law"


ANSWERABLE_KINDS = frozenset(
    {
        Kind.LEGAL_RULE,
        Kind.CASE_OUTCOME,
        Kind.PROCEDURE,
        Kind.CASE_NAME,
        Kind.CITATION,
        Kind.HINDI,
    }
)

QuestionId = Annotated[str, StringConstraints(pattern=r"^q\d{3}$")]
DocId = Annotated[str, StringConstraints(pattern=r"^\d{4}_\d{1,2}_\d+_\d+$")]  # 2025_1_1442_1453
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class EvalQuestion(BaseModel):
    # forbid: a misspelt field ("gold_doc_id") fails instead of being dropped silently.
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: QuestionId
    question: Text
    kind: Kind
    answerable: bool
    gold_doc_ids: tuple[DocId, ...] = ()
    gold_answer: Text | None = None
    evidence: Text | None = None  # copied exactly from a gold judgment
    notes: Text | None = None

    @model_validator(mode="after")
    def fields_agree_with_answerable(self) -> Self:
        if self.answerable != (self.kind in ANSWERABLE_KINDS):
            expected = "answerable" if self.kind in ANSWERABLE_KINDS else "unanswerable"
            raise ValueError(f"kind {self.kind.value!r} is for {expected} questions")
        gold = {
            "gold_doc_ids": self.gold_doc_ids,
            "gold_answer": self.gold_answer,
            "evidence": self.evidence,
        }
        if self.answerable:
            if missing := [name for name, value in gold.items() if not value]:
                raise ValueError(f"an answerable question needs {', '.join(missing)}")
        elif present := [name for name, value in gold.items() if value]:
            raise ValueError(f"an unanswerable question must not have {', '.join(present)}")
        if len(set(self.gold_doc_ids)) != len(self.gold_doc_ids):
            raise ValueError("gold_doc_ids has a duplicate")
        return self


class QuestionFileError(ValueError):
    """A line of the questions file is not valid JSON or not a valid record."""


def load_questions(path: Path = QUESTIONS_PATH) -> list[EvalQuestion]:
    """Read and validate every line. Errors name the line, so the record is easy to find."""
    questions = []
    errors = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            questions.append(EvalQuestion.model_validate(json.loads(line)))
        except json.JSONDecodeError as error:
            errors.append(f"line {number}: not JSON: {error}")
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'record'}: {e['msg']}" for e in error.errors()
            )
            errors.append(f"line {number}: {details}")
    if errors:
        raise QuestionFileError(f"{path}:\n" + "\n".join(errors))
    return questions
