"""Evaluate retrieval, generated answers and abstention on all 50 questions.

    uv run --env-file .env python -m evals.run_eval
    uv run --env-file .env python -m evals.run_eval --resume
    uv run python -m evals.run_eval --retrieval-only
    uv run --env-file .env python -m evals.run_eval --answer-provider openai \
        --answer-model gpt-6-luna --reuse-from evals/results/gpt6_luna.json \
        --output evals/results/gpt6_luna_haiku.json   # Luna's answers, rejudged by Haiku

Defaults to production dense search, Sonnet answers and Haiku 5.5 judging. Chunking,
embedding, collection and both depths come from --config (default evals/configs/baseline.yaml:
the generator sees 5 passages and recall scores the top 10); the chunks file must have been
made with that config. Answer and judge providers/models can be
selected independently. OpenAI-compatible providers use Chat Completions, OPENAI_API_KEY
and optional OPENAI_BASE_URL. Use --openai-output-mode json_object or text for servers
without JSON Schema support; all modes are validated locally.
Each retrieval, answer and verdict is saved atomically to --output (default
evals/results/baseline.json). --resume reuses completed stages after an interruption;
repeat the same model/provider flags. Changed questions, corpus or evaluation settings
require a new output file. --reuse-from copies compatible retrieval and answers into a
new run, and always rejudges to keep judges' scores separate.
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import anthropic
import openai
from qdrant_client.http.exceptions import ResponseHandlingException

import config
from config import DEFAULT_PIPELINE, PipelineConfig, RetrievalConfig
from evals.metrics import (
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_SYSTEM,
    RANKED_K,
    AnswerableGrade,
    Judgment,
    UnanswerableGrade,
    judge_answer,
    judge_answer_openai,
    recall_at_k,
    summarise,
)
from evals.schema import QUESTIONS_PATH, EvalQuestion, load_questions
from generate.answer import (
    BACKUP_MODEL,
    EFFORT,
    FALLBACK_BETA,
    MAX_TOKENS,
    MODEL,
    SYSTEM,
    Answer,
    AnswerUnavailable,
    generate,
    make_client,
)
from generate.openai_compat import (
    JSON_INSTRUCTION,
    OPENAI_ANSWER_SYSTEM,
    CitedAnswer,
    OutputMode,
    TokenParameter,
    generate_openai,
)
from ingest.chunk import Chunk, check_chunks_match, chunks_path
from ingest.embed import DEFAULT, connect, embed_texts, load_model
from ingest.fetch import write_atomic
from retrieve.search import Hit, search

DEFAULT_OUTPUT = Path(__file__).with_name("results") / "baseline.json"


@dataclass(frozen=True)
class ModelOptions:
    answer_provider: str = "anthropic"
    answer_model: str = MODEL
    judge_provider: str = "anthropic"
    judge_model: str = JUDGE_MODEL
    openai_base_url: str = "https://api.openai.com/v1"
    openai_output_mode: OutputMode = "json_schema"
    openai_token_parameter: TokenParameter = "max_completion_tokens"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def fingerprint(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


DEFAULT_OPTIONS = ModelOptions()


def settings(
    corpus: bytes,
    options: ModelOptions = DEFAULT_OPTIONS,
    pipeline: PipelineConfig = DEFAULT,
) -> dict:
    """Enough provenance to prevent mixing a resumed run with a different experiment.

    Chunk size and overlap are not listed: the corpus hash covers them. The keys are those
    of the saved baseline runs, so the baseline config gives exactly their settings.
    """
    result = {
        "search": pipeline.retrieval.search,
        "collection": pipeline.collection,
        "embedding_model": pipeline.embedder.model,
        "embedding_revision": pipeline.embedder.revision,
        "embedding_device": config.EMBED_DEVICE,
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "answer_k": pipeline.retrieval.answer_k,
        "retrieval_k": pipeline.retrieval.top_k,
        "answer_model": options.answer_model,
        "backup_model": BACKUP_MODEL,
        "effort": EFFORT,
        "max_tokens": MAX_TOKENS,
        "fallback_beta": FALLBACK_BETA,
        "answer_prompt_sha256": fingerprint(SYSTEM),
        "judge_model": options.judge_model,
        "judge_max_tokens": JUDGE_MAX_TOKENS,
        "judge_prompt_sha256": fingerprint(JUDGE_SYSTEM),
    }
    # Preserve the original Anthropic settings so its checkpoint can still resume.
    for role in ("answer", "judge"):
        if getattr(options, f"{role}_provider") == "openai":
            result[f"{role}_provider"] = "openai"
            result[f"{role}_openai_base_url"] = options.openai_base_url.rstrip("/")
            result[f"{role}_openai_output_mode"] = options.openai_output_mode
            result[f"{role}_openai_token_parameter"] = options.openai_token_parameter
    if options.answer_provider == "openai":
        for field in ("backup_model", "effort", "fallback_beta"):
            del result[field]
        result["answer_prompt_sha256"] = fingerprint(OPENAI_ANSWER_SYSTEM + JSON_INSTRUCTION)
        result["answer_schema_sha256"] = fingerprint(CitedAnswer.model_json_schema())
    if options.judge_provider == "openai":
        result["judge_prompt_sha256"] = fingerprint(JUDGE_SYSTEM + JSON_INSTRUCTION)
        result["judge_schema_sha256"] = fingerprint(
            [AnswerableGrade.model_json_schema(), UnanswerableGrade.model_json_schema()]
        )
    return result


def new_run(questions: Sequence[EvalQuestion], run_settings: dict) -> dict:
    if not questions:
        raise ValueError("the question set is empty")
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("the question set contains duplicate ids")
    return {
        "schema_version": 1,
        "started_at": now(),
        "completed_at": None,
        "complete": False,
        "settings": run_settings,
        "questions_sha256": fingerprint([q.model_dump(mode="json") for q in questions]),
        "summary": {},
        "questions": [
            {
                "question": q.model_dump(mode="json"),
                "retrieval": None,
                "answer": None,
                "judgment": None,
            }
            for q in questions
        ],
    }


def open_run(path: Path, expected: dict, resume: bool) -> dict:
    if not path.exists():
        if resume:
            raise ValueError(f"no saved run to resume: {path}")
        return expected
    if not resume:
        raise ValueError(f"{path} already exists; use --resume or a different --output")
    record = json.loads(path.read_text(encoding="utf-8"))
    for field in ("schema_version", "settings", "questions_sha256"):
        if record.get(field) != expected[field]:
            raise ValueError(f"saved {field} differs; use a new --output")
    if [r["question"] for r in record["questions"]] != [
        r["question"] for r in expected["questions"]
    ]:
        raise ValueError("saved questions differ; use a new --output")
    return record


def reuse_stages(record: dict, source_path: Path) -> None:
    """Fork compatible retrieval/answers into a new experiment; always rejudge its answers."""
    source = json.loads(source_path.read_text(encoding="utf-8"))
    for field in ("schema_version", "questions_sha256"):
        if source.get(field) != record[field]:
            raise ValueError(f"source {field} differs; cannot reuse stages")
    if [r["question"] for r in source["questions"]] != [r["question"] for r in record["questions"]]:
        raise ValueError("source questions differ; cannot reuse stages")
    retrieval_fields = (
        "search",
        "collection",
        "embedding_model",
        "embedding_revision",
        "embedding_device",
        "corpus_sha256",
        "retrieval_k",
    )
    if any(source["settings"].get(k) != record["settings"].get(k) for k in retrieval_fields):
        raise ValueError("source retrieval settings differ; cannot reuse stages")

    def answer_settings(run_settings: dict) -> dict:
        return {
            k: v
            for k, v in run_settings.items()
            if k.startswith("answer_")
            or k in ("backup_model", "effort", "max_tokens", "fallback_beta")
        }

    same_answer = answer_settings(source["settings"]) == answer_settings(record["settings"])
    for old, new in zip(source["questions"], record["questions"], strict=True):
        new["retrieval"] = copy.deepcopy(old["retrieval"])
        if same_answer:
            new["answer"] = copy.deepcopy(old["answer"])
    record["reused_from"] = str(source_path)


def save_run(record: dict, path: Path) -> None:
    record["summary"] = summarise(record["questions"])
    record["complete"] = all(r["judgment"] is not None for r in record["questions"])
    if record["complete"] and record["completed_at"] is None:
        record["completed_at"] = now()
    write_atomic(path, (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode())


def answer_record(answer: Answer) -> dict:
    if not answer.complete or not answer.text.strip():
        raise ValueError("generator returned an empty or truncated answer; it cannot be scored")
    # The corpus is fingerprinted. Save chunk ids rather than repeating all passage text.
    return {
        "text": answer.text,
        "parts": [asdict(part) for part in answer.parts],
        "chunk_ids": [hit.chunk.id for hit in answer.hits],
        "model": answer.model,
        "complete": answer.complete,
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "token_usage": answer.token_usage,
        "seconds": answer.seconds,
        "first_words": answer.first_words,
    }


def evaluate(
    record: dict,
    chunks: Mapping[str, Chunk],
    search_fn: Callable[[str, int], list[Hit]],
    generate_fn: Callable[[str, list[Hit]], Answer],
    judge_fn: Callable[[EvalQuestion, str], Judgment],
    checkpoint: Callable[[], None],
    progress: Callable[[str], None],
    *,
    retrieval_only: bool = False,
    generate_only: bool = False,
    retrieval: RetrievalConfig = DEFAULT.retrieval,
) -> None:
    """Run missing stages only. Errors propagate after saving every successful stage.

    retrieval must be the config the record's settings came from; open_run refuses to
    resume a run whose saved settings, both depths included, differ.
    """
    rows = record["questions"]
    for row in rows:
        question = EvalQuestion.model_validate(row["question"])
        if row["retrieval"] is not None:
            continue
        progress(f"{question.id}: retrieving top {retrieval.top_k}")
        hits = search_fn(question.question, retrieval.top_k)
        # Detect a stale Qdrant collection before feeding the judge a different corpus.
        if any(chunks.get(hit.chunk.id) != hit.chunk for hit in hits):
            raise ValueError(
                "Qdrant differs from the local chunks; sync with python -m ingest.embed"
            )
        doc_ids = [hit.chunk.doc_id for hit in hits]
        row["retrieval"] = {
            "hits": [
                {"chunk_id": h.chunk.id, "doc_id": h.chunk.doc_id, "score": h.score} for h in hits
            ],
            **{
                f"recall@{k}": recall_at_k(doc_ids, question.gold_doc_ids, k)
                if question.answerable
                else None
                for k in (5, 10)
            },
        }
        checkpoint()
    if retrieval_only:
        return
    for index, row in enumerate(rows, 1):
        question = EvalQuestion.model_validate(row["question"])
        if row["judgment"] is not None:
            continue
        if row["answer"] is None:
            model = record["settings"].get("answer_model", MODEL)
            progress(f"{question.id} ({index}/{len(rows)}): generating with {model}")
            hits = [
                Hit(score=h["score"], chunk=chunks[h["chunk_id"]])
                for h in row["retrieval"]["hits"][: retrieval.answer_k]
            ]
            row["answer"] = answer_record(generate_fn(question.question, hits))
            checkpoint()
        if generate_only:
            continue
        model = record["settings"].get("judge_model", JUDGE_MODEL)
        progress(f"{question.id} ({index}/{len(rows)}): judging with {model}")
        judgment = judge_fn(question, row["answer"]["text"])
        judgment.grade.check_question(question)
        row["judgment"] = {**asdict(judgment), "grade": judgment.grade.model_dump()}
        checkpoint()


def format_report(record: dict) -> str:
    s = summarise(record["questions"])
    state = "COMPLETE" if record["complete"] else "INCOMPLETE"
    lines = [
        f"{state}: {s['questions']} questions ({s['answerable']} answerable, "
        f"{s['unanswerable']} unanswerable)",
        f"Retrieved {s['retrieved']}, generated {s['generated']}, judged {s['judged']}.",
    ]
    for k in (5, 10):
        value = s[f"recall@{k}"]
        score = f"{value:.2%}" if value is not None else "pending"
        lines.append(f"Recall@{k}: {score} ({s['recall_questions']} answerable questions)")
    value = s[f"mrr@{RANKED_K}"]
    score = f"{value:.3f}" if value is not None else "pending"
    lines.append(f"MRR@{RANKED_K}: {score} ({s['recall_questions']} answerable questions)")
    for key, label in (
        ("answer_correctness", "Answer correctness"),
        ("correct_abstention", "Correct abstention"),
        ("false_abstention", "False abstention on answerable questions"),
    ):
        value = s[key]
        score = f"{value['rate']:.2%}" if value["rate"] is not None else "pending"
        lines.append(f"{label}: {score} ({value['passed']}/{value['total']} judged)")
    return "\n".join(lines)


# ------------------------------------------------------------------ one experiment


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """The answer and judge model flags, shared with evals.runner."""
    parser.add_argument("--answer-provider", choices=("anthropic", "openai"), default="anthropic")
    parser.add_argument("--answer-model", help="required for OpenAI-compatible answers")
    parser.add_argument("--judge-provider", choices=("anthropic", "openai"), default="anthropic")
    parser.add_argument("--judge-model", help="required for an OpenAI-compatible judge")
    parser.add_argument(
        "--openai-output-mode",
        choices=("json_schema", "json_object", "text"),
        default="json_schema",
        help="JSON support of the compatible server (default json_schema)",
    )
    parser.add_argument(
        "--openai-token-parameter",
        choices=("max_completion_tokens", "max_tokens"),
        default="max_completion_tokens",
        help="use max_tokens for older compatible servers",
    )


def model_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ModelOptions:
    for role in ("answer", "judge"):
        model = getattr(args, f"{role}_model")
        if getattr(args, f"{role}_provider") == "openai" and not (model and model.strip()):
            parser.error(f"--{role}-model is required with --{role}-provider openai")
    return ModelOptions(
        answer_provider=args.answer_provider,
        answer_model=args.answer_model or MODEL,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model or JUDGE_MODEL,
        openai_base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        openai_output_mode=args.openai_output_mode,
        openai_token_parameter=args.openai_token_parameter,
    )


def load_corpus(pipeline: PipelineConfig) -> tuple[bytes, dict[str, Chunk]]:
    """The config's chunks file, checked to be the config's chunks, raw and by chunk id."""
    path = chunks_path(pipeline)
    check_chunks_match(pipeline, path)
    corpus = path.read_bytes()
    chunks = {
        c.id: c for line in corpus.splitlines() if line.strip() for c in [Chunk(**json.loads(line))]
    }
    return corpus, chunks


def open_experiment(
    pipeline: PipelineConfig,
    options: ModelOptions,
    questions: Sequence[EvalQuestion],
    output: Path,
    *,
    resume: bool,
    reuse_from: Path | None = None,
) -> tuple[dict, dict[str, Chunk]]:
    """A new run, or the saved one to resume, and the chunks it is scored against."""
    corpus, chunks = load_corpus(pipeline)
    record = open_run(output, new_run(questions, settings(corpus, options, pipeline)), resume)
    if reuse_from:
        reuse_stages(record, reuse_from)
    save_run(record, output)
    return record, chunks


def complete_stages(
    record: dict,
    chunks: Mapping[str, Chunk],
    pipeline: PipelineConfig,
    options: ModelOptions,
    output: Path,
    progress: Callable[[str], None],
    *,
    retrieval_only: bool = False,
    generate_only: bool = False,
) -> None:
    """Run the stages the record lacks, saving after each one. Errors propagate."""
    if record["complete"]:
        return

    def checkpoint() -> None:
        save_run(record, output)

    # A fully retrieved checkpoint can generate and judge without Qdrant or the model.
    qdrant = None
    claude = None
    compatible = None
    try:
        if any(r["retrieval"] is None for r in record["questions"]):
            warnings.filterwarnings("ignore", "Failed to obtain server version")
            qdrant = connect()
            if not qdrant.collection_exists(pipeline.collection):
                raise ValueError(
                    f"Qdrant has no {pipeline.collection!r}; run python -m ingest.embed"
                )
            progress("Loading the search model...")
            load_model(pipeline.embedder)

        def client() -> anthropic.Anthropic:
            nonlocal claude
            if claude is None:
                claude = make_client()
            if not (claude.api_key or claude.auth_token or claude.credentials):
                raise ValueError(
                    "No Anthropic credentials. Set ANTHROPIC_API_KEY in .env and run "
                    "`uv run --env-file .env python -m evals.run_eval --resume`, "
                    "or sign in with `ant auth login`."
                )
            return claude

        def openai_client() -> openai.OpenAI:
            nonlocal compatible
            if compatible is None:
                if not os.environ.get("OPENAI_API_KEY"):
                    raise ValueError(
                        "Set OPENAI_API_KEY in .env for the OpenAI-compatible endpoint"
                    )
                compatible = openai.OpenAI(
                    base_url=options.openai_base_url,
                    max_retries=4,
                    timeout=120,
                )
            return compatible

        def generate_answer(question: str, hits: list[Hit]) -> Answer:
            if options.answer_provider == "openai":
                return generate_openai(
                    openai_client(),
                    question,
                    hits,
                    model=options.answer_model,
                    output_mode=options.openai_output_mode,
                    token_parameter=options.openai_token_parameter,
                )
            return generate(client(), question, hits, model=options.answer_model)

        def judge(question: EvalQuestion, text: str) -> Judgment:
            if options.judge_provider == "openai":
                return judge_answer_openai(
                    openai_client(),
                    question,
                    text,
                    model=options.judge_model,
                    output_mode=options.openai_output_mode,
                    token_parameter=options.openai_token_parameter,
                )
            return judge_answer(client(), question, text, model=options.judge_model)

        evaluate(
            record,
            chunks,
            lambda question, k: search(
                qdrant,
                question,
                k,
                embed=lambda texts: embed_texts(texts, pipeline.embedder),
                collection=pipeline.collection,
            ),
            generate_answer,
            judge,
            checkpoint,
            progress,
            retrieval_only=retrieval_only,
            generate_only=generate_only,
            retrieval=pipeline.retrieval,
        )
    finally:
        if qdrant is not None:
            qdrant.close()
        if claude is not None:
            claude.close()
        if compatible is not None:
            compatible.close()


# Errors that stop a run but leave its saved stages usable with --resume.
STOPPING_ERRORS = (
    OSError,
    ValueError,
    anthropic.APIError,
    anthropic.CredentialsError,
    openai.APIError,
    AnswerUnavailable,
    ResponseHandlingException,
)


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_PIPELINE, help="pipeline YAML")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse-from", type=Path, help="reuse compatible retrieval/answers in a new run"
    )
    add_model_arguments(parser)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="save retrieval without API calls"
    )
    parser.add_argument(
        "--generate-only", action="store_true", help="save answers and leave judging for --resume"
    )
    args = parser.parse_args(argv)
    if args.resume and args.reuse_from:
        parser.error("--resume and --reuse-from cannot be combined")
    if args.retrieval_only and args.generate_only:
        parser.error("--retrieval-only and --generate-only cannot be combined")
    options = model_options(parser, args)
    record = None
    try:
        pipeline = PipelineConfig.from_yaml(args.config)
        questions = load_questions(args.questions)
        record, chunks = open_experiment(
            pipeline,
            options,
            questions,
            args.output,
            resume=args.resume,
            reuse_from=args.reuse_from,
        )
        complete_stages(
            record,
            chunks,
            pipeline,
            options,
            args.output,
            progress,
            retrieval_only=args.retrieval_only,
            generate_only=args.generate_only,
        )
    except KeyboardInterrupt:
        progress(f"Interrupted. Saved stages remain in {args.output}; rerun with --resume.")
        return 130
    except STOPPING_ERRORS as error:
        progress(f"Evaluation stopped: {error}")
        if record is not None:
            progress(f"Saved stages remain in {args.output}; rerun with --resume.")
            print(format_report(record))
        return 2
    print(format_report(record))
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
