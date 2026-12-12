from dataclasses import replace

import pytest

from evals.run import (
    DEEP_K,
    Result,
    evidence_rank,
    format_report,
    gold_rank,
    hits_within,
    mrr,
    rank_all,
)
from evals.schema import EvalQuestion
from ingest.chunk import Chunk
from retrieve.search import Hit
from tests.conftest import make_chunk

GOLD = "2025_1_1442_1453"


def hit(doc_id: str, text: str = "other words") -> Hit:
    return Hit(score=0.5, chunk=replace(Chunk(**make_chunk(1)), doc_id=doc_id, text=text))


def question(qid: str = "q001", kind: str = "legal_rule") -> EvalQuestion:
    return EvalQuestion.model_validate(
        {
            "id": qid,
            "question": "Can she claim maintenance?",
            "kind": kind,
            "answerable": True,
            "gold_doc_ids": [GOLD],
            "gold_answer": "Yes.",
            "evidence": "Maintenance cannot be denied",
        }
    )


def test_gold_first():
    assert gold_rank([hit(GOLD), hit("2025_9_1_2")], (GOLD,)) == 1


def test_gold_third():
    assert gold_rank([hit("2025_9_1_2"), hit("2025_9_1_2"), hit(GOLD)], (GOLD,)) == 3


def test_gold_missing():
    assert gold_rank([hit("2025_9_1_2")], (GOLD,)) is None


def test_evidence_rank_ignores_line_breaks():
    hits = [hit(GOLD, "Held: nothing here"), hit(GOLD, "Held: Maintenance\ncannot  be denied.")]
    assert evidence_rank(hits, "Maintenance cannot be denied") == 2
    assert evidence_rank(hits[:1], "Maintenance cannot be denied") is None


def test_metrics():
    ranks = [1, 3, None, 10]
    assert hits_within(ranks, 5) == 2
    assert hits_within(ranks, 50) == 3
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 10) / 4)
    with pytest.raises(ValueError):
        mrr([])


def test_rank_all_searches_answerable_questions_only():
    unanswerable = EvalQuestion.model_validate(
        {"id": "q041", "question": "GST?", "kind": "outside_criminal_law", "answerable": False}
    )
    calls = []

    def fake_search(text: str, k: int) -> list[Hit]:
        calls.append((text, k))
        return [hit("2025_9_1_2"), hit(GOLD, "Maintenance cannot be denied")]

    results = rank_all([question(), unanswerable], fake_search)
    assert calls == [("Can she claim maintenance?", DEEP_K)]
    assert results == [Result(question(), gold=2, evidence=2)]


def test_report_lists_misses():
    results = [
        Result(question("q001"), gold=1, evidence=1),
        Result(question("q002", "citation"), gold=8, evidence=None),
    ]
    report = format_report(results)
    assert "gold judgment          1/2      2/2   0.56" in report
    assert "evidence passage       1/2      1/2   0.50" in report
    assert "  citation      0/1" in report
    assert "q002  gold  8  evidence  -" in report
    assert "q001  gold" not in report
