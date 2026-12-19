import pytest
import yaml

from config import DEFAULT_PIPELINE, default_pipeline
from evals.run_eval import new_run
from evals.runner import (
    format_comparison,
    load_configs,
    make_summary,
    moved,
    per_question,
    seen_by_generator,
)
from evals.schema import EvalQuestion
from ingest.chunk import Chunk
from ingest.embed import IndexReport
from tests.conftest import make_chunk
from tests.test_evals import answerable, unanswerable

BASELINE = default_pipeline()
WIDER = BASELINE.model_copy(
    update={"name": "wider", "retrieval": BASELINE.retrieval.model_copy(update={"answer_k": 8})}
)


def write_config(tmp_path, name, **changes):
    data = yaml.safe_load(DEFAULT_PIPELINE.read_text())
    data["name"] = name
    for section, values in changes.items():
        if isinstance(values, dict):
            data[section].update(values)
        else:
            data[section] = values
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


# ------------------------------------------------------------------ configs


def test_configs_that_index_alike_may_share_a_collection(tmp_path):
    paths = [write_config(tmp_path, "a"), write_config(tmp_path, "b", retrieval={"answer_k": 8})]
    assert [p.name for p in load_configs(paths)] == ["a", "b"]


def test_configs_that_chunk_differently_may_not_share_a_collection(tmp_path):
    paths = [write_config(tmp_path, "a"), write_config(tmp_path, "b", chunker={"size": 400})]
    with pytest.raises(ValueError, match="share collection"):
        load_configs(paths)


def test_config_names_must_differ(tmp_path):
    path = write_config(tmp_path, "a")
    with pytest.raises(ValueError, match="names must differ"):
        load_configs([path, path])


# ------------------------------------------------------------------ scores


def doc(n: int) -> str:
    """A document id per chunk number, shaped like a real one."""
    return f"2025_1_{n}_{n}"


def question(qid: str, gold: str) -> EvalQuestion:
    data = answerable()
    data.update(id=qid, gold_doc_ids=[gold], evidence="text 7")
    return EvalQuestion.model_validate(data)


def retrieved(record: dict, ranked: dict[str, list[int]]) -> dict:
    """Give each question its hits: chunk numbers, best first."""
    for row in record["questions"]:
        numbers = ranked.get(row["question"]["id"], [])
        row["retrieval"] = {
            "hits": [
                {"chunk_id": make_chunk(n)["id"], "doc_id": make_chunk(n)["doc_id"], "score": 0.5}
                for n in numbers
            ]
        }
    return record


def chunks_with_docs() -> dict[str, Chunk]:
    """Chunks 1-10; chunk n belongs to document doc(n)."""
    return {make_chunk(n)["id"]: Chunk(**{**make_chunk(n), "doc_id": doc(n)}) for n in range(1, 11)}


def test_seen_counts_only_the_passages_the_answer_model_read():
    questions = [question("q001", doc(7)), question("q002", doc(1))]
    record = retrieved(
        new_run([*questions, EvalQuestion.model_validate(unanswerable())], {}),
        {"q001": [1, 2, 3, 4, 5, 6, 7], "q002": [1, 2]},
    )
    chunks = chunks_with_docs()
    # q001's gold judgment and evidence are at rank 7: unseen at answer_k 5, seen at 8.
    assert seen_by_generator(record, chunks, BASELINE) == {
        "q001": {"gold": 0, "evidence": False},
        "q002": {"gold": 1, "evidence": False},
    }
    assert seen_by_generator(record, chunks, WIDER)["q001"] == {"gold": 1, "evidence": True}


def test_moved_lists_gains_and_losses_and_skips_the_unjudged():
    before = {"q001": {"correct": False}, "q002": {"correct": True}, "q003": {"correct": None}}
    after = {"q001": {"correct": True}, "q002": {"correct": False}, "q003": {"correct": True}}
    assert moved(before, after, "correct") == {"gained": ["q001"], "lost": ["q002"]}


def test_the_comparison_sets_each_config_against_the_first(tmp_path):
    questions = [question("q001", doc(7))]
    chunks = chunks_with_docs()
    records = {
        name: retrieved(new_run(questions, {"judge_model": "judge"}), {"q001": list(range(1, 11))})
        for name in ("baseline", "wider")
    }
    for record in records.values():
        record["summary"] = {
            "recall@5": 0.0,
            "recall@10": 1.0,
            "mrr@10": 1 / 7,
            "answer_correctness": {"passed": 0, "total": 0, "rate": None},
            "correct_abstention": {"passed": 0, "total": 0, "rate": None},
            "false_abstention": {"passed": 0, "total": 0, "rate": None},
        }
    report = IndexReport(chunks=10, texts=10, cached=7, embedded=3, upserted=3, deleted=0)
    summary = make_summary(
        "test",
        [BASELINE, WIDER],
        records,
        {BASELINE.collection: chunks},
        {BASELINE.collection: report},
        {"baseline": tmp_path / "baseline.json", "wider": tmp_path / "wider.json"},
    )
    wider = summary["configs"][1]
    assert wider["scores"]["gold_seen"] == 1.0
    assert wider["against_first"]["gold_seen"] == {"gained": ["q001"], "lost": []}
    assert per_question(records["wider"], chunks, WIDER)["q001"]["correct"] is None
    table = format_comparison(summary)
    assert "| baseline (incomplete) | 800/100 | 10 | 10 / 5 | 0.00% | 100.00% | 0.143 |" in table
    assert "| wider (incomplete) | 800/100 | 10 | 10 / 8 |" in table
    assert "| 7 / 3 |" in table
    assert "- Gold seen: gained q001; lost none" in table
