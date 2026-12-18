import json
from dataclasses import replace

import pytest

from evals import run
from evals.metrics import mrr
from evals.run import (
    DEEP_K,
    Result,
    compare,
    evidence_rank,
    format_report,
    gold_rank,
    hits_within,
    mcnemar_p,
    rank_all,
    to_record,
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


# ------------------------------------------------------------------ saved runs


def row(qid: str, gold, evidence=None, question: str = "same words") -> dict:
    return {
        "id": qid,
        "kind": "legal_rule",
        "question": question,
        "gold": gold,
        "evidence": evidence,
    }


def test_record_keeps_each_question_and_round_trips_as_json():
    results = [
        Result(question("q001"), gold=1, evidence=None),
        Result(question("q002", "citation"), gold=8, evidence=8),
    ]
    record = json.loads(json.dumps(to_record(results, "dense")))
    assert record["name"] == "dense"
    assert record["n"] == 2
    assert record["summary"]["gold"] == {"hit@5": 1, "hit@50": 2, "mrr": pytest.approx(0.5625)}
    assert record["summary"]["evidence"]["hit@50"] == 1
    assert record["questions"][1] == {
        "id": "q002",
        "kind": "citation",
        "question": "Can she claim maintenance?",
        "gold": 8,
        "evidence": 8,
    }


def test_mcnemar_p():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(1, 1) == 1.0
    assert mcnemar_p(0, 6) == pytest.approx(2 / 64)  # 6 gained, none lost
    assert mcnemar_p(1, 3) == pytest.approx(2 * 5 / 16)  # 4 changed: not convincing


def test_compare_lists_moves_and_counts_hit5():
    before = [row("q1", 8), row("q2", 2), row("q3", 1, 1), row("q4", 3), row("q5", 1, 9)]
    after = [
        row("q1", 1),  # gained
        row("q2", None),  # lost
        row("q3", 1, 1),  # same
        row("q4", 4),  # moved, still a hit
        row("q5", 1, 2),  # only the evidence passage moved
    ]
    result = compare(before, after)
    assert [c["id"] for c in result.changed] == ["q1", "q2", "q4", "q5"]
    assert result.changed[1]["gold"] == (2, None)
    assert (result.gained, result.lost) == (1, 1)
    assert result.p == 1.0


def test_compare_refuses_different_questions():
    with pytest.raises(ValueError, match="different questions"):
        compare([row("q1", 1)], [row("q2", 1)])
    # The same id reused for another question, as when two eval sets were written apart.
    with pytest.raises(ValueError, match="q1"):
        compare([row("q1", 1)], [row("q1", 1, question="other words")])


def test_save_then_compare(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    for name, gold in [("dense", 8), ("hybrid", 1)]:
        record = to_record([Result(question("q001"), gold=gold, evidence=None)], name)
        (tmp_path / f"{name}.json").write_text(json.dumps(record))
    assert run.main(["--compare", "dense", "hybrid"]) == 0
    out = capsys.readouterr().out
    assert "q001  legal_rule    gold  8 -> 1   evidence  - -> -" in out
    assert "1 gained, 0 lost" in out


def test_compare_names_a_missing_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    assert run.main(["--compare", "dense", "hybrid"]) == 2
    assert "--save dense" in capsys.readouterr().err
