import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from config import DEFAULT_PIPELINE, PipelineConfig, RetrievalConfig, default_pipeline
from evals import run_eval
from evals.metrics import JUDGE_MODEL, Grade, Judgment
from evals.run_eval import (
    ModelOptions,
    answer_record,
    evaluate,
    format_report,
    new_run,
    open_run,
    reuse_stages,
    save_run,
    settings,
)
from evals.schema import EvalQuestion, load_questions
from generate.answer import MODEL, Answer, Part
from ingest.chunk import Chunk
from retrieve.search import Hit
from tests.conftest import make_chunk, write_corpus
from tests.test_evals import answerable, unanswerable
from tests.test_openai_compat import candidate, completion

# What evaluate() uses unless given another config.
ANSWER_K = default_pipeline().retrieval.answer_k
RETRIEVAL_K = default_pipeline().retrieval.top_k


def fake_answer(question, hits):
    return Answer(
        question=question,
        parts=(Part("Yes, the reference agrees."),),
        hits=tuple(hits),
        model=MODEL,
        complete=True,
        input_tokens=100,
        output_tokens=20,
        seconds=1.0,
    )


def fake_judgment(question, text):
    return Judgment(
        grade=Grade(
            correct=True if question.answerable else None,
            abstained=not question.answerable,
            reason="Test verdict.",
        ),
        model=JUDGE_MODEL,
        input_tokens=100,
        output_tokens=20,
        seconds=0.5,
    )


def test_full_50_question_orchestration_uses_top_five_and_saves_all_stages(tmp_path):
    questions = load_questions()
    hits = [Hit(score=0.5, chunk=Chunk(**make_chunk(i))) for i in range(1, 12)]
    chunks = {h.chunk.id: h.chunk for h in hits}
    record = new_run(questions, {"judge_model": JUDGE_MODEL})
    path = tmp_path / "run.json"
    calls = []

    def search(question, k):
        calls.append(("search", k))
        return hits[:k]

    def generate(question, passages):
        calls.append(("generate", len(passages)))
        assert passages == hits[:ANSWER_K]
        return replace(
            fake_answer(question, passages),
            token_usage={"prompt_tokens_details": {"cached_tokens": 64}},
        )

    def judge(question, text):
        calls.append(("judge", question.id))
        return fake_judgment(question, text)

    def checkpoint():
        save_run(record, path)

    evaluate(record, chunks, search, generate, judge, checkpoint, lambda _: None)
    saved = json.loads(path.read_text())
    assert saved["complete"] is True
    assert saved["completed_at"] is not None
    assert saved["summary"]["generated"] == saved["summary"]["judged"] == 50
    assert saved["questions"][0]["answer"]["token_usage"] == {
        "prompt_tokens_details": {"cached_tokens": 64}
    }
    assert saved["summary"]["answer_correctness"] == {"passed": 40, "total": 40, "rate": 1}
    assert saved["summary"]["correct_abstention"] == {"passed": 10, "total": 10, "rate": 1}
    assert sum(c == ("search", RETRIEVAL_K) for c in calls) == 50
    assert sum(c == ("generate", ANSWER_K) for c in calls) == 50
    assert "COMPLETE: 50 questions" in format_report(saved)
    calls.clear()
    resumed = open_run(path, new_run(questions, {"judge_model": JUDGE_MODEL}), True)
    evaluate(resumed, chunks, search, generate, judge, checkpoint, lambda _: None)
    assert calls == []


def test_judge_failure_keeps_answer_and_resumes_without_regenerating(tmp_path):
    question = EvalQuestion.model_validate(answerable())
    hit = Hit(score=0.5, chunk=Chunk(**make_chunk(1)))
    record = new_run([question], {})
    path = tmp_path / "partial.json"

    def checkpoint():
        save_run(record, path)

    def broken_judge(*_):
        raise ValueError("malformed verdict")

    with pytest.raises(ValueError, match="malformed"):
        evaluate(
            record,
            {hit.chunk.id: hit.chunk},
            lambda *_: [hit],
            fake_answer,
            broken_judge,
            checkpoint,
            lambda _: None,
        )
    saved = json.loads(path.read_text())
    assert saved["questions"][0]["answer"]["model"] == MODEL
    assert saved["questions"][0]["judgment"] is None
    assert saved["complete"] is False
    assert saved["summary"]["answer_correctness"]["rate"] is None

    def unexpected(*_):
        pytest.fail("completed search and generation must be reused")

    evaluate(
        record,
        {hit.chunk.id: hit.chunk},
        unexpected,
        unexpected,
        fake_judgment,
        checkpoint,
        lambda _: None,
    )
    assert record["complete"] is True


def test_retrieval_only_includes_unanswerable_but_excludes_them_from_recall(tmp_path):
    questions = [EvalQuestion.model_validate(q) for q in (answerable(), unanswerable())]
    hit = Hit(score=0.5, chunk=Chunk(**make_chunk(1)))
    record = new_run(questions, {})

    def unexpected(*_):
        pytest.fail("retrieval only must not call the API")

    evaluate(
        record,
        {hit.chunk.id: hit.chunk},
        lambda *_: [hit],
        unexpected,
        unexpected,
        lambda: save_run(record, tmp_path / "retrieval.json"),
        lambda _: None,
        retrieval_only=True,
    )
    assert record["summary"]["retrieved"] == 2
    assert record["summary"]["recall_questions"] == 1
    assert record["questions"][1]["retrieval"]["recall@5"] is None
    assert record["complete"] is False


def test_resume_refuses_overwrite_and_changed_experiments(tmp_path):
    questions = [EvalQuestion.model_validate(answerable())]
    record = new_run(questions, {"effort": "medium"})
    path = tmp_path / "run.json"
    save_run(record, path)
    with pytest.raises(ValueError, match="already exists"):
        open_run(path, record, False)
    with pytest.raises(ValueError, match="settings differs"):
        open_run(path, new_run(questions, {"effort": "low"}), True)
    changed = [questions[0].model_copy(update={"gold_answer": "Changed reference."})]
    with pytest.raises(ValueError, match="questions_sha256 differs"):
        open_run(path, new_run(changed, record["settings"]), True)
    with pytest.raises(ValueError, match="duplicate ids"):
        new_run(questions * 2, {})
    with pytest.raises(ValueError, match="empty"):
        new_run([], {})


def test_stale_qdrant_and_truncated_generation_fail_instead_of_scoring(tmp_path):
    question = EvalQuestion.model_validate(answerable())
    hit = Hit(score=0.5, chunk=Chunk(**make_chunk(1)))
    record = new_run([question], {})
    with pytest.raises(ValueError, match="Qdrant differs"):
        evaluate(
            record, {}, lambda *_: [hit], fake_answer, fake_judgment, lambda: None, lambda _: None
        )
    assert record["questions"][0]["retrieval"] is None
    with pytest.raises(ValueError, match="truncated"):
        answer_record(replace(fake_answer(question.question, [hit]), complete=False))


def test_main_reports_missing_credentials_and_preserves_retrieval(tmp_path, monkeypatch, capsys):
    question = EvalQuestion.model_validate(answerable())
    corpus = tmp_path / "chunks.jsonl"
    write_corpus(corpus, [make_chunk(1)])
    monkeypatch.setattr(run_eval, "CHUNKS_PATH", corpus)
    monkeypatch.setattr(run_eval, "load_questions", lambda _: [question])
    closed = []
    monkeypatch.setattr(
        run_eval,
        "make_client",
        lambda: SimpleNamespace(
            api_key=None, auth_token=None, credentials=None, close=lambda: closed.append(True)
        ),
    )
    record = new_run([question], run_eval.settings(corpus.read_bytes()))
    record["questions"][0]["retrieval"] = {
        "hits": [
            {"chunk_id": make_chunk(1)["id"], "doc_id": make_chunk(1)["doc_id"], "score": 0.5}
        ],
        "recall@5": 0,
        "recall@10": 0,
    }
    path = tmp_path / "run.json"
    save_run(record, path)
    assert run_eval.main(["--output", str(path), "--resume"]) == 2
    output = capsys.readouterr()
    assert "No Anthropic credentials" in output.err
    assert "ant auth login" in output.err
    assert "INCOMPLETE" in output.out
    assert "Retrieved 1, generated 0, judged 0" in output.out
    assert closed == [True]
    assert json.loads(path.read_text())["questions"][0]["answer"] is None


def test_reuse_preserves_only_compatible_stages_and_never_mixes_judges(tmp_path):
    question = EvalQuestion.model_validate(answerable())
    source = new_run([question], settings(b"corpus"))
    source["questions"][0].update(
        {
            "retrieval": {"hits": [], "recall@5": 0, "recall@10": 0},
            "answer": {"text": "Saved answer"},
            "judgment": {"grade": {"correct": True, "abstained": False}},
        }
    )
    path = tmp_path / "source.json"
    save_run(source, path)
    options = ModelOptions(judge_provider="openai", judge_model="judge-model")
    new = new_run([question], settings(b"corpus", options))
    reuse_stages(new, path)
    assert new["questions"][0]["answer"] == source["questions"][0]["answer"]
    assert new["questions"][0]["retrieval"] == source["questions"][0]["retrieval"]
    assert new["questions"][0]["judgment"] is None
    options = replace(options, answer_provider="openai", answer_model="answer-model")
    new = new_run([question], settings(b"corpus", options))
    reuse_stages(new, path)
    assert new["questions"][0]["retrieval"] is not None
    assert new["questions"][0]["answer"] is None
    assert new["questions"][0]["judgment"] is None
    with pytest.raises(ValueError, match="retrieval settings"):
        reuse_stages(new_run([question], settings(b"changed corpus", options)), path)


def test_main_uses_both_openai_backends_and_custom_endpoint_without_anthropic(
    tmp_path, monkeypatch, capsys
):
    questions = [EvalQuestion.model_validate(q) for q in (answerable(), unanswerable())]
    corpus = tmp_path / "chunks.jsonl"
    write_corpus(corpus, [make_chunk(1)])
    monkeypatch.setattr(run_eval, "CHUNKS_PATH", corpus)
    monkeypatch.setattr(run_eval, "load_questions", lambda _: questions)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://compatible.example/v1")
    calls = []

    def handler(request):
        assert str(request.url) == "https://compatible.example/v1/chat/completions"
        body = json.loads(request.content)
        calls.append(body)
        if body["model"] == "answer-model":
            data = candidate(sentence=0)
        else:
            question = json.loads(body["messages"][1]["content"])
            data = {
                "correct": True if question["answerable"] else None,
                "abstained": not question["answerable"],
                "reason": "Test verdict.",
            }
        return httpx2.Response(200, json=completion(data, model=body["model"]))

    real_constructor = openai.OpenAI

    def make_openai(**kwargs):
        return real_constructor(
            **kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
        )

    monkeypatch.setattr(run_eval.openai, "OpenAI", make_openai)
    monkeypatch.setattr(run_eval, "make_client", lambda: pytest.fail("Anthropic must not be used"))
    source = new_run(questions, settings(corpus.read_bytes()))
    for row in source["questions"]:
        row["retrieval"] = {
            "hits": [
                {"chunk_id": make_chunk(1)["id"], "doc_id": make_chunk(1)["doc_id"], "score": 0.5}
            ],
            "recall@5": 0 if row["question"]["answerable"] else None,
            "recall@10": 0 if row["question"]["answerable"] else None,
        }
    source_path = tmp_path / "source.json"
    output_path = tmp_path / "openai.json"
    save_run(source, source_path)
    argv = [
        "--reuse-from",
        str(source_path),
        "--output",
        str(output_path),
        "--answer-provider",
        "openai",
        "--answer-model",
        "answer-model",
        "--judge-provider",
        "openai",
        "--judge-model",
        "judge-model",
    ]
    assert run_eval.main(argv) == 0
    saved = json.loads(output_path.read_text())
    assert saved["complete"]
    assert saved["settings"]["answer_provider"] == "openai"
    assert saved["settings"]["judge_provider"] == "openai"
    assert saved["summary"]["answer_correctness"]["passed"] == 1
    assert saved["summary"]["correct_abstention"]["passed"] == 1
    assert [call["model"] for call in calls] == ["answer-model", "judge-model"] * 2
    assert "COMPLETE: 2 questions" in capsys.readouterr().out
    calls.clear()
    assert run_eval.main(["--resume", *argv[2:]]) == 0
    assert calls == []


def test_openai_model_names_are_required_before_any_calls(capsys):
    for role in ("answer", "judge"):
        with pytest.raises(SystemExit) as error:
            run_eval.main([f"--{role}-provider", "openai"])
        assert error.value.code == 2
        assert f"--{role}-model is required" in capsys.readouterr().err


def test_generate_only_saves_answers_without_calling_judge_then_resumes(tmp_path):
    questions = [EvalQuestion.model_validate(q) for q in (answerable(), unanswerable())]
    hit = Hit(score=0.5, chunk=Chunk(**make_chunk(1)))
    chunks = {hit.chunk.id: hit.chunk}
    record = new_run(questions, {})
    path = tmp_path / "generated.json"

    def unexpected(*_):
        pytest.fail("this stage must not run")

    def checkpoint():
        save_run(record, path)

    evaluate(
        record,
        chunks,
        lambda *_: [hit],
        fake_answer,
        unexpected,
        checkpoint,
        lambda _: None,
        generate_only=True,
    )
    assert record["summary"]["generated"] == 2
    assert record["summary"]["judged"] == 0
    evaluate(record, chunks, unexpected, unexpected, fake_judgment, checkpoint, lambda _: None)
    assert record["complete"]


def test_baseline_config_gives_the_baseline_runs_settings():
    """Everything but the corpus hash and the device, which depend on the machine."""
    path = Path(__file__).parent.parent / "evals" / "results" / "baseline_2026-12-13.json"
    recorded = json.loads(path.read_text())["settings"]
    options = ModelOptions(
        answer_provider="openai",
        answer_model="gpt-6-luna",
        judge_provider="openai",
        judge_model="gpt-6-luna",
    )
    pipeline = PipelineConfig.from_yaml(DEFAULT_PIPELINE)
    made = settings(b"corpus", options, pipeline)
    for machine_dependent in ("corpus_sha256", "embedding_device"):
        del made[machine_dependent], recorded[machine_dependent]
    assert made == recorded


def test_depths_come_from_the_config(tmp_path):
    question = EvalQuestion.model_validate(answerable())
    hits = [Hit(score=0.5, chunk=Chunk(**make_chunk(i))) for i in range(1, 12)]
    record = new_run([question], {})
    asked = []

    def search(text, k):
        asked.append(k)
        return hits[:k]

    def generate(text, passages):
        asked.append(len(passages))
        return fake_answer(text, passages)

    evaluate(
        record,
        {h.chunk.id: h.chunk for h in hits},
        search,
        generate,
        fake_judgment,
        lambda: None,
        lambda _: None,
        retrieval=RetrievalConfig(search="dense", top_k=8, answer_k=3),
    )
    assert asked == [8, 3]
