"""Run several pipeline configs end to end, and compare them in one table.

Usage (from the repo root, with Qdrant running: docker compose up -d):
    uv run --env-file .env python -m evals.runner \\
        evals/configs/baseline.yaml evals/configs/small_chunks.yaml --name chunk_size \\
        --answer-provider openai --answer-model gpt-6-luna \\
        --judge-provider openai --judge-model gpt-6-luna
    uv run python -m evals.runner evals/configs/*.yaml --name search --retrieval-only

For each config, in the order given:
  1. chunk the judgments into the config's chunks file (seconds);
  2. embed only the texts its model's vectors file lacks, and sync its Qdrant collection;
  3. evaluate it with evals.run_eval: retrieval, then answers and verdicts.
Configs that chunk and embed alike share one collection, so steps 1-2 run once for them.

Writes evals/results/NAME/: CONFIG.json per config, in run_eval's format, so evals.cost and
run_eval --resume work on it; summary.json; and comparison.md, which sets every config
against the first. Repeat the command to resume: finished stages are kept, and a config
whose settings differ from its saved run is refused rather than mixed into it.
"""

import argparse
import json
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient

from config import PipelineConfig
from evals import run_eval
from evals.cost import estimate_cost
from evals.metrics import recall_at_k
from evals.run import evidence_rank
from evals.schema import QUESTIONS_PATH, EvalQuestion, load_questions
from ingest.chunk import Chunk, chunk_settings, chunks_path, write_chunks
from ingest.embed import IndexReport, connect, index
from retrieve.search import Hit

RESULTS_DIR = Path(__file__).resolve().parent / "results"
Log = Callable[[str], None]


# ------------------------------------------------------------------ configs and indexes


def load_configs(paths: Sequence[Path]) -> list[PipelineConfig]:
    """Read every config, and refuse a set that could not be compared safely."""
    pipelines = [PipelineConfig.from_yaml(path) for path in paths]
    names = [p.name for p in pipelines]
    if len(set(names)) != len(names):
        raise ValueError(f"config names must differ, got {names}: each names a result file")
    by_collection: dict[str, PipelineConfig] = {}
    for pipeline in pipelines:
        first = by_collection.setdefault(pipeline.collection, pipeline)
        if chunk_settings(first) != chunk_settings(pipeline):
            raise ValueError(
                f"configs {first.name!r} and {pipeline.name!r} share collection "
                f"{pipeline.collection!r} but chunk or embed differently: give one its own"
            )
    return pipelines


def build_indexes(
    pipelines: Sequence[PipelineConfig], client: QdrantClient, log: Log
) -> dict[str, IndexReport]:
    """Chunk and index each distinct collection once; returns what each one took."""
    reports: dict[str, IndexReport] = {}
    for pipeline in pipelines:
        if pipeline.collection in reports:
            log(f"[{pipeline.name}] shares {pipeline.collection!r}, already indexed")
            continue
        log(f"[{pipeline.name}] chunking into {chunks_path(pipeline).name}")
        write_chunks(pipeline, chunks_path(pipeline))
        reports[pipeline.collection] = index(
            pipeline, client, log=lambda message, name=pipeline.name: log(f"[{name}] {message}")
        )
    return reports


# ------------------------------------------------------------------ scores


def seen_by_generator(
    record: dict, chunks: Mapping[str, Chunk], pipeline: PipelineConfig
) -> dict[str, dict]:
    """Per answerable question: did the passages the answer model read hold the gold
    judgment (recall@answer_k) and the evidence quote?"""
    k = pipeline.retrieval.answer_k
    seen = {}
    for row in record["questions"]:
        question = EvalQuestion.model_validate(row["question"])
        if not question.answerable or row["retrieval"] is None:
            continue
        assert question.evidence is not None  # the schema requires it when answerable
        hits = [
            Hit(score=h["score"], chunk=chunks[h["chunk_id"]]) for h in row["retrieval"]["hits"][:k]
        ]
        seen[question.id] = {
            "gold": recall_at_k([h.chunk.doc_id for h in hits], question.gold_doc_ids, k),
            "evidence": evidence_rank(hits, question.evidence) is not None,
        }
    return seen


def cost_usd(record: dict) -> float | None:
    """Estimated API cost, when the run made calls to the API evals.cost has prices for."""
    try:
        estimate = estimate_cost(record)
    except (ValueError, KeyError):
        return None
    calls = sum(stage["calls"] for stage in estimate["stages"].values())
    return estimate["estimated_total_usd"] if calls else None


def scores(record: dict, chunks: Mapping[str, Chunk], pipeline: PipelineConfig) -> dict:
    s = record["summary"]
    seen = seen_by_generator(record, chunks, pipeline).values()
    n = len(seen)
    return {
        "recall@5": s["recall@5"],
        "recall@10": s["recall@10"],
        "mrr@10": s["mrr@10"],
        "gold_seen": sum(q["gold"] for q in seen) / n if n else None,
        "evidence_seen": {"passed": sum(q["evidence"] for q in seen), "total": n},
        "answer_correctness": s["answer_correctness"],
        "correct_abstention": s["correct_abstention"],
        "false_abstention": s["false_abstention"],
        "cost_usd": cost_usd(record),
    }


def per_question(record: dict, chunks: Mapping[str, Chunk], pipeline: PipelineConfig) -> dict:
    """id -> whether the gold judgment was seen, and whether the answer was correct."""
    seen = seen_by_generator(record, chunks, pipeline)
    result = {}
    for row in record["questions"]:
        qid = row["question"]["id"]
        if qid not in seen:
            continue
        judged = row["judgment"]
        result[qid] = {
            "gold_seen": seen[qid]["gold"] == 1,
            "correct": None if judged is None else judged["grade"]["correct"] is True,
        }
    return result


def moved(before: dict, after: dict, field: str) -> dict[str, list[str]]:
    """Questions that gained or lost `field` from one config to the next."""
    shared = [q for q in before if q in after]
    known = [q for q in shared if before[q][field] is not None and after[q][field] is not None]
    return {
        "gained": [q for q in known if after[q][field] and not before[q][field]],
        "lost": [q for q in known if before[q][field] and not after[q][field]],
    }


# ------------------------------------------------------------------ the report


def make_summary(
    name: str,
    pipelines: Sequence[PipelineConfig],
    records: Mapping[str, dict],
    chunks: Mapping[str, Mapping[str, Chunk]],
    reports: Mapping[str, IndexReport],
    run_files: Mapping[str, Path],
) -> dict:
    first = pipelines[0]
    baseline = per_question(records[first.name], chunks[first.collection], first)
    configs = []
    for pipeline in pipelines:
        record, corpus = records[pipeline.name], chunks[pipeline.collection]
        questions = per_question(record, corpus, pipeline)
        configs.append(
            {
                "name": pipeline.name,
                "config": pipeline.model_dump(),
                "run_file": run_files[pipeline.name].name,
                "complete": record["complete"],
                "index": asdict(reports[pipeline.collection]),
                "scores": scores(record, corpus, pipeline),
                "against_first": {
                    field: moved(baseline, questions, field) for field in ("gold_seen", "correct")
                },
            }
        )
    settings = records[first.name]["settings"]
    return {
        "name": name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions_sha256": records[first.name]["questions_sha256"],
        "answer_model": settings.get("answer_model"),
        "judge_model": settings.get("judge_model"),
        "configs": configs,
    }


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.2%}"


def count(score: dict) -> str:
    """passed/total, or '-' before anything was judged."""
    return "-" if not score["total"] else f"{score['passed']}/{score['total']}"


def format_comparison(summary: dict) -> str:
    first = summary["configs"][0]
    lines = [
        f"# {summary['name']}",
        "",
        f"Made {summary['created_at']} by `python -m evals.runner`. Answers by "
        f"`{summary['answer_model']}`, judged by `{summary['judge_model']}`.",
        "",
        "| Config | Chunks (size/overlap) | Chunks | top_k / answer_k | Recall@5 | Recall@10 "
        "| MRR@10 | Gold seen | Evidence seen | Correct | Correct abstention | False abstention "
        "| Cost (USD) | Texts cached / embedded |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: |",
    ]
    for config in summary["configs"]:
        c, s, i = config["config"], config["scores"], config["index"]
        name = config["name"] + ("" if config["complete"] else " (incomplete)")
        mrr = "-" if s["mrr@10"] is None else f"{s['mrr@10']:.3f}"
        usd = "-" if s["cost_usd"] is None else f"{s['cost_usd']:.4f}"
        lines.append(
            f"| {name} | {c['chunker']['size']}/{c['chunker']['overlap']} | {i['chunks']} "
            f"| {c['retrieval']['top_k']} / {c['retrieval']['answer_k']} "
            f"| {percent(s['recall@5'])} | {percent(s['recall@10'])} | {mrr} "
            f"| {percent(s['gold_seen'])} | {count(s['evidence_seen'])} "
            f"| {count(s['answer_correctness'])} | {count(s['correct_abstention'])} "
            f"| {count(s['false_abstention'])} | {usd} | {i['cached']} / {i['embedded']} |"
        )
    lines += [
        "",
        "Recall is over the 40 answerable questions, so one question is 2.5 points. *Gold "
        "seen* is recall at answer_k: the gold judgment among the passages the answer model "
        "read. *Evidence seen* counts questions whose evidence quote was in one of them. "
        "*Texts cached / embedded* is what this run found in the vectors file and what it "
        "had to embed; configs sharing a collection show the same index.",
        "",
        "Retrieval repeats exactly. Answers and verdicts do not: a question or two moving in "
        "*Correct* can be the models varying, not the config.",
    ]
    for config in summary["configs"][1:]:
        lines += ["", f"## {config['name']} against {first['name']}", ""]
        for field, label in (("gold_seen", "Gold seen"), ("correct", "Correct")):
            change = config["against_first"][field]
            gained = ", ".join(change["gained"]) or "none"
            lost = ", ".join(change["lost"]) or "none"
            lines.append(f"- {label}: gained {gained}; lost {lost}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="+", type=Path, help="pipeline YAML files")
    parser.add_argument("--name", required=True, help=f"results go to {RESULTS_DIR.name}/NAME/")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    run_eval.add_model_arguments(parser)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="index and retrieve; no API calls"
    )
    args = parser.parse_args(argv)
    options = run_eval.model_options(parser, args)
    out_dir = RESULTS_DIR / args.name
    log = run_eval.progress

    try:
        pipelines = load_configs(args.configs)
        questions = load_questions(args.questions)
        warnings.filterwarnings("ignore", "Failed to obtain server version")
        client = connect()
        try:
            reports = build_indexes(pipelines, client, log)
        finally:
            client.close()

        out_dir.mkdir(parents=True, exist_ok=True)
        records, chunks, run_files = {}, {}, {}
        for pipeline in pipelines:
            path = run_files[pipeline.name] = out_dir / f"{pipeline.name}.json"
            log(f"[{pipeline.name}] evaluating -> {path}")
            record, corpus = run_eval.open_experiment(
                pipeline, options, questions, path, resume=path.exists()
            )
            run_eval.complete_stages(
                record,
                corpus,
                pipeline,
                options,
                path,
                lambda message, name=pipeline.name: log(f"[{name}] {message}"),
                retrieval_only=args.retrieval_only,
            )
            records[pipeline.name], chunks[pipeline.collection] = record, corpus
    except KeyboardInterrupt:
        log(f"Interrupted. Finished stages are saved in {out_dir}; repeat the command.")
        return 130
    except run_eval.STOPPING_ERRORS as error:
        log(f"Runner stopped: {error}")
        log(f"Finished stages are saved in {out_dir}; repeat the command to resume.")
        return 2

    summary = make_summary(args.name, pipelines, records, chunks, reports, run_files)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = format_comparison(summary)
    (out_dir / "comparison.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"Saved {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
