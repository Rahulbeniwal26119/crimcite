# crimcite

Cited answers to questions about Indian criminal law, drawn from Supreme Court of India
judgments. Every statement in an answer points to the exact sentence of the judgment it
rests on, and when the judgments it finds don't answer the question, it says so instead
of guessing.

> **Not legal advice.** crimcite is a research prototype. Its answers can be incomplete or
> wrong. Check every cited passage in the judgment itself, and consult a lawyer about your
> own situation.

> **Source available, not open source.** You may read this code, but no licence is granted
> to use, copy, modify or distribute it. See [LICENSE](LICENSE).

## How it works

1. **Fetch** ([ingest/fetch.py](ingest/fetch.py)): downloads a pinned set of 100 criminal
   judgments and checks each PDF against the SHA-256 hash in
   [ingest/manifest.json](ingest/manifest.json).
2. **Parse and chunk** ([ingest/parse.py](ingest/parse.py),
   [ingest/chunk.py](ingest/chunk.py)): extracts the text page by page and splits it into
   passages of up to 800 tokens, keeping the reporter's headnotes apart from the court's
   own words.
3. **Embed** ([ingest/embed.py](ingest/embed.py)): embeds each passage with `BAAI/bge-m3`
   and stores it in [Qdrant](https://qdrant.tech/).
4. **Search** ([retrieve/search.py](retrieve/search.py)): finds the passages closest in
   meaning to the question.
5. **Answer** ([generate/answer.py](generate/answer.py)): a language model answers from the
   top 5 passages only, citing a sentence for each claim. The application checks that every
   citation points to a real sentence of a passage it was given.

## Running it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/), Docker and an Anthropic API key.
Embedding runs much faster on a GPU.

```sh
uv sync
cp .env.example .env              # then add ANTHROPIC_API_KEY
docker compose up -d              # Qdrant, on localhost only

uv run python -m ingest.fetch     # download and verify the judgments
uv run python -m ingest.chunk
HF_HUB_OFFLINE=0 uv run --env-file .env python -m ingest.embed   # first run downloads the model

uv run --env-file .env python cli.py ask "Is a confession made to the police admissible?"
```

## Evaluation

[evals/questions.jsonl](evals/questions.jsonl) holds 50 questions: 40 that the library
can answer, each with an expected answer and the quotation that supports it, and 10 that
it cannot, where the right response is to say so.

- [evals/run.py](evals/run.py) measures search alone, at no cost.
- [evals/run_eval.py](evals/run_eval.py) measures the full pipeline. One model writes
  each answer; a second model call grades it against the expected answer.
- [evals/runner.py](evals/runner.py) runs several configs end to end and writes a
  comparison table.

Chunking, the embedding model and retrieval depth are set by a pipeline config in
[evals/configs/](evals/configs/); [baseline.yaml](evals/configs/baseline.yaml) is the
default and reproduces the baseline. To try a change, copy it, edit the copy, and give it
its own `collection` if it chunks or embeds differently. Then compare it with the baseline:

```sh
uv run --env-file .env python -m evals.runner \
    evals/configs/baseline.yaml evals/configs/small_chunks.yaml --name my_experiment \
    --answer-provider openai --answer-model gpt-6-luna \
    --judge-provider openai --judge-model gpt-6-luna    # or --retrieval-only, at no cost
```

Each collection has its own chunks file, `data/chunks/COLLECTION.jsonl`. Vectors are kept
per model in `data/embeddings/MODEL@REVISION.parquet`, keyed by the text's hash and never
pruned, so a text any config has embedded is never embedded again.

The baseline of 2026-12-13, with GPT-6 Luna writing and grading, is in
[experiments.md](experiments.md):

| Measure | Result |
| --- | --- |
| Expected judgments found in the top 5 passages (recall@5) | 86% |
| Answerable questions answered correctly | 30 of 40 |
| Unanswerable questions correctly declined | 10 of 10 |
| Answerable questions wrongly declined | 8 of 40 |

In 7 of the 8 wrongly declined questions, the passage holding the answer never reached
the model: search missed the judgment, or found it but not the paragraph with the ruling.
Search is the next thing to improve: hybrid keyword and semantic search, then a reranker.

## Development

```sh
uv run pytest
uv run pre-commit install         # ruff, formatting and file checks before each commit
```

The tests need no API key, GPU or Qdrant.

Outside contributions are not accepted. Bug reports and questions are welcome as issues.

## Data

The judgments come from the AWS Open Data
[Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/)
dataset, maintained by Dattam Labs and licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The judgments themselves are not
stored in this repository; excerpts quoted in the evaluation files remain under that
licence.
