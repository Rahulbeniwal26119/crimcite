import json

import pytest
from pydantic import ValidationError

from evals.check import Passage, find_evidence, find_problems, normalise
from evals.schema import EvalQuestion, QuestionFileError, load_questions

DOC = "2025_1_1442_1453"


def answerable(**changes) -> dict:
    record = {
        "id": "q001",
        "question": "Can she claim maintenance from her second husband?",
        "kind": "legal_rule",
        "answerable": True,
        "gold_doc_ids": [DOC],
        "gold_answer": "Yes.",
        "evidence": "Maintenance cannot be denied",
    }
    return record | changes


def unanswerable(**changes) -> dict:
    record = {
        "id": "q041",
        "question": "How much GST is on a restaurant bill?",
        "kind": "outside_criminal_law",
        "answerable": False,
    }
    return record | changes


# ------------------------------------------------------------------ schema


def test_valid_records_pass():
    assert EvalQuestion.model_validate(answerable()).gold_doc_ids == (DOC,)
    assert EvalQuestion.model_validate(unanswerable()).gold_answer is None


@pytest.mark.parametrize("field", ["gold_doc_ids", "gold_answer", "evidence"])
def test_answerable_needs_its_gold_fields(field):
    record = answerable()
    del record[field]
    with pytest.raises(ValidationError, match=f"needs {field}"):
        EvalQuestion.model_validate(record)


def test_unanswerable_must_not_have_gold_fields():
    with pytest.raises(ValidationError, match="must not have gold_doc_ids"):
        EvalQuestion.model_validate(unanswerable(gold_doc_ids=[DOC]))


def test_kind_must_agree_with_answerable():
    with pytest.raises(ValidationError, match="'legal_rule' is for answerable"):
        EvalQuestion.model_validate(answerable(answerable=False))


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "Q1"},
        {"gold_doc_ids": ["2025-1-1442-1453"]},
        {"kind": "trivia"},
        {"question": "   "},
        {"gold_doc_ids": [DOC, DOC]},
        {"gold_doc_id": [DOC]},  # misspelt field
    ],
)
def test_bad_records_fail(changes):
    with pytest.raises(ValidationError):
        EvalQuestion.model_validate(answerable(**changes))


def test_load_names_the_bad_line(tmp_path):
    path = tmp_path / "questions.jsonl"
    lines = [json.dumps(answerable()), "", "{not json", json.dumps(unanswerable(gold_answer="x"))]
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(QuestionFileError) as error:
        load_questions(path)
    assert "line 3: not JSON" in str(error.value)
    assert "line 4: record: Value error, an unanswerable question must not have gold_answer" in str(
        error.value
    )


def test_the_committed_question_set_is_valid():
    questions = load_questions()
    assert len(questions) == 50


# ------------------------------------------------------------------ checks against the library


def passages(text: str) -> dict[str, list[Passage]]:
    return {DOC: [Passage(f"{DOC}:0001", DOC, "headnote", normalise(text))]}


def test_evidence_matches_across_line_breaks():
    question = EvalQuestion.model_validate(answerable(evidence="Maintenance cannot be denied"))
    found = find_evidence(question, passages("Held: Maintenance\ncannot   be denied to her."))
    assert [p.chunk_id for p in found] == [f"{DOC}:0001"]


def set_of(n_answerable: int, n_unanswerable: int) -> list[EvalQuestion]:
    return [
        EvalQuestion.model_validate(answerable(id=f"q{i:03d}")) for i in range(n_answerable)
    ] + [
        EvalQuestion.model_validate(unanswerable(id=f"q{100 + i:03d}"))
        for i in range(n_unanswerable)
    ]


def test_a_complete_set_has_no_problems():
    assert find_problems(set_of(40, 10), {DOC}, passages("Maintenance cannot be denied")) == []


def test_problems_are_reported():
    questions = set_of(39, 10)
    questions.append(questions[0])  # a duplicate id
    unknown_doc = answerable(id="q200", gold_doc_ids=["2025_9_1_2"])
    questions.append(EvalQuestion.model_validate(unknown_doc))
    questions.append(EvalQuestion.model_validate(answerable(id="q201", evidence="never said")))
    problems = find_problems(questions, {DOC}, passages("Maintenance cannot be denied"))
    assert problems == [
        "q000: id used 2 times",
        "42 answerable questions, expected 40",
        "q200: not in the library: 2025_9_1_2",
        f"q201: evidence not found in {DOC}",
    ]
