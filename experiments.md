# Experiments

## B0 — dense retrieval baseline, 2026-12-13

The baseline is the current RAG pipeline measured before changing retrieval. It is the
reference point for later experiments: run the same questions after a change and compare
both the scores and the individual answers. This experiment measures the GPT-6 Luna
configuration approved for this project; it is not a Sonnet/Haiku result.

### Configuration and provenance

| Component | Baseline configuration |
| --- | --- |
| Library | 100 Supreme Court criminal judgments; 1,893 chunks |
| Chunking | Up to 800 tokens, 100-token overlap; court text and reporter headnotes kept separate |
| Embeddings | `BAAI/bge-m3`, revision `5617a9f61b028005a4858fdac845db406aefb181` |
| Retrieval | Dense cosine search in Qdrant, collection `chunks_bge_m3` |
| Retrieval depth | Top 10 chunks saved; only the first 5 given to the answer model |
| Answer model | OpenAI `gpt-6-luna`, structured JSON with locally resolved sentence citations |
| Judge | OpenAI `gpt-6-luna`, one structured verdict per question against the gold answer and evidence |
| Dataset | All 50 records in `evals/questions.jsonl`: 40 answerable, 10 unanswerable |
| Retrieval improvements | No BM25, hybrid fusion, reranking, query rewriting, or web fallback |
| Code | Based on `da83a5d`, with API usage capture and the cost-report helper added for this run |
| Pipeline config | [evals/configs/baseline.yaml](evals/configs/baseline.yaml), written afterwards; see "Reproducing B0 from its config" below |

Anthropic hit its usage limit during the earlier evaluation. GPT-6 Luna was explicitly
approved for both generation and judging. The runner's defaults are still Anthropic;
the reproduction command below selects the actual providers and models used here.

This was a **fresh full run**: retrieval, answers, and verdicts were recomputed for all
50 questions. It did not use `--reuse-from`, `--generate-only`, or a previous checkpoint.
Questions, gold labels, retrieval settings, and prompts were kept fixed.

- Run: [baseline_2026-12-13.json](evals/results/baseline_2026-12-13.json).
- Cost report: [baseline_2026-12-13_cost.json](evals/results/baseline_2026-12-13_cost.json).
- Prior completed run: [gpt6_luna.json](evals/results/gpt6_luna.json). Its `reused_from`
  names `gpt6_luna_haiku.json`, a checkpoint that held the same retrieval and answers but
  no verdicts; it was deleted, since `gpt6_luna.json` contains everything it had.
- Start/end: 2026-12-13T10:01:28+00:00 to 2026-12-13T10:07:36+00:00 (UTC; 15:31:28–15:37:36 IST).
- Corpus SHA-256: `2489f8a53e9894014c839c2e9d3911ccdcd93ca23d03004ecc128a599a59a583`.
- Question fingerprint: `01ac0d1f7527f3c3db42d1778106b77fa688072639d21de4b72741720192a50e`.

The run also records model names, provider URLs, embedding revision, and prompt/schema
hashes. Each question retains its ranked chunk IDs and scores, answer text and citations,
judge verdict and reason, API token usage, and generation/judging times. Progress is saved
atomically after every retrieval, answer, and verdict.

### Results

| Metric | Result | Denominator / coverage |
| --- | --- | --- |
| Recall@5 | 86.25% | 34 full + 1 half-credit questions / 40 |
| Recall@10 | 93.75% | 37 full + 1 half-credit questions / 40 |
| Answer correctness | 75% | 30 / 40 |
| Correct abstention on unanswerable questions | 100% | 10 / 10 |
| False abstention on answerable questions | 20% | 8 / 40 |
| Completed stages | 50 retrieved, 50 generated, 50 judged | 50 / 50, complete=true |

The earlier completed run scored 77.5% (31/40) correctness, with the same recall and
abstention totals. This fresh run scores 75% (30/40). Its retrieved chunk IDs match the
earlier run for every question. Only `q038` changes correctness verdict; generated answers
were recomputed too, so the difference cannot be attributed solely to judge randomness.
See the human-review note below. The earlier score has not been replaced or relabelled.

These are document-recall scores at **chunk ranks**. Several chunks from the same case
occupy several ranks but earn credit for that gold judgment only once. A hit from the
right judgment does not prove that the passage contains the answer.

For each answerable question:

```text
recall@k = distinct gold judgments found in the first k chunks / gold judgments listed
```

Then average those 40 question scores, giving each question equal weight. At k=5,
34 questions have recall 1, one has recall 0.5, and five have recall 0:
`(34 + 0.5) / 40 = 86.25%`. At k=10, 37 have recall 1, one has recall 0.5, and two have
recall 0: `(37 + 0.5) / 40 = 93.75%`.

Answer correctness counts `correct=true` among the 40 answerable questions. Correct
abstention counts `abstained=true` among the 10 unanswerable questions. False abstention
counts `abstained=true` among the 40 answerable questions and is an error. Correctness is
`null` for unanswerable questions; those questions are excluded from recall and answer
correctness. Unanswerable means unsupported by this library, not necessarily unknowable
from other sources. API errors and missing verdicts do not count as successful refusals.

### Cost and latency

| Stage | Calls | Ordinary input | Cache reads | Cache writes | Output tokens | Estimated USD |
| --- | --- | --- | --- | --- | --- | --- |
| Answer generation | 50 | 150 | 0 | 301,714 | 30,686 | $0.05307225 |
| Evaluation judge | 50 | 39,231 | 0 | 0 | 9,317 | $0.00858160 |
| Total | 100 | 39,381 | 0 | 301,714 | 40,003 | $0.06165385 |

These are estimates from the usage returned for the 100 saved successful API responses,
using standard USD prices checked on 2026-12-13: ordinary input $0.10, cached reads $0.01,
cache writes $0.125, and output $0.50 per million tokens.
[Model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna).

Input categories are disjoint. Cache writes replace the ordinary input rate for those
tokens; they are not an additional full input charge. Output already includes reasoning
tokens, so reasoning is not added again.
[Cache accounting](https://developers.openai.com/api/docs/guides/prompt-caching).

```text
ordinary_input = prompt_tokens - cached_tokens - cache_write_tokens
USD = (ordinary_input * 0.10 + cached_tokens * 0.01
       + cache_write_tokens * 0.125 + completion_tokens * 0.50) / 1,000,000
```

Across 50 questions, generation averaged **$0.00106145 per answer**.
Including the evaluation judge, the run averaged **$0.00123308 per question**,
for **$0.06165385 total** (about 6.17 US cents). Judging is an offline
evaluation expense, not part of serving an answer. Prompt tokens total 341,095; all cache
reads were zero in this run.

This is not an invoice or total project spend. It excludes earlier development runs,
failed/retried requests absent from the saved responses, ingestion, local embedding
compute/electricity, Qdrant hosting, taxes, and account-specific discounts or credits.
Local retrieval made no paid embedding API calls; local compute is not priced here.
The older completed run lacks cache breakdowns, so its exact cost cannot be reconstructed
using this method.

The complete run took **368 seconds (6 min 8 s)** from the recorded start to completion,
including model loading, retrieval, API calls, and checkpointing. Per-call latency below
is for generation or judging only, not a full interactive question including retrieval.
P95 uses the nearest-rank definition. This OpenAI adapter is non-streaming, so time to
first token was not measured.

| Stage | Median | P95 |
| --- | --- | --- |
| Generation API call | 4.40 s | 9.31 s |
| Judge API call | 1.74 s | 4.93 s |

### Three major failure patterns

1. **Dense retrieval misses names and citations.** `q030`, the Sanjay Dutt case-name
   question, and `q035`, the `2025 INSC 141` question, have no gold judgment in the first
   10 chunks. For the S.C.R. citation questions `q034` and `q036`, the gold judgment first
   appears at rank 8, outside the five passages used for generation. These are false
   refusals on questions the library can answer. Candidate next experiment: exact citation
   normalization and BM25 plus dense retrieval, evaluated on the unchanged questions.

2. **Finding the right case does not find its holding.** For `q024`, the gold case
   `2025_7_2108_2147` appears at ranks 1, 4, and 5. The retrieved text contains arguments,
   the question before the court, and statutory provisions; it omits the decisive answer.
   The model refuses despite recall@5=1. For `q004`, the single-eyewitness question, the
   gold case first appears at rank 6, so the generator never sees it: recall@5=0 and
   recall@10=1. Candidate next experiment: retrieve more candidates, rerank for evidence
   that answers the question, and test expansion to adjacent holding/conclusion chunks.
   Simply increasing k is a hypothesis to test, not a demonstrated improvement.

3. **Related passages can support a reference-incorrect answer.** For `q001`, about
   written grounds of arrest, seven of the first ten chunks are from Vihaan Kumar.
   The other listed gold case, Mihir Rajesh Shah (`2025_11_291_326`), is absent. The model
   cites a retrieved passage saying writing is not required, conflicting with the gold
   answer's written-grounds requirement. The judge marks the answer wrong without marking
   it an abstention. The citations resolve to real text, yet the answer fails the reference.
   Candidate next experiment: document diversity and retrieval of the exact issue, followed
   by explicit handling of conflicting authorities. Sorting by date alone would not resolve
   legal applicability.

The first two patterns explain retrieval-related false refusals. The third shows why
matching citation text alone is insufficient. These diagnoses use the saved passages and
outputs; the proposed fixes have not been implemented or scored in this experiment.

### Every failed answerable question

Ranks below refer to chunks from any listed gold judgment, not necessarily a chunk that
contains the decisive evidence. An em dash means no gold judgment in the first 10.

| Question | Kind | Recall@5 | Recall@10 | First gold rank | Observed verdict |
| --- | --- | --- | --- | --- | --- |
| q001 | legal_rule | 0.5 | 0.5 | 1 | Wrong answer against gold |
| q004 | legal_rule | 0.0 | 1.0 | 6 | False abstention |
| q024 | procedure | 1.0 | 1.0 | 1 | False abstention |
| q030 | case_name | 0.0 | 0.0 | — | False abstention |
| q031 | case_name | 1.0 | 1.0 | 1 | False abstention |
| q033 | case_name | 1.0 | 1.0 | 1 | False abstention |
| q034 | citation | 0.0 | 1.0 | 8 | False abstention |
| q035 | citation | 0.0 | 0.0 | — | False abstention |
| q036 | citation | 0.0 | 1.0 | 8 | False abstention |
| q038 | hindi | 1.0 | 1.0 | 1 | Judge rejected outcome caveat; human review needed |

### Interpretation limits

- Forty answerable questions is a small set: one changed verdict moves correctness by
  2.5 percentage points. The ten unanswerable examples do not establish universal refusal
  reliability. Repeated runs and a larger held-out set are needed before claiming gains.
- Generator and judge are the same model, which can introduce correlated errors or
  preferences. This is an automated baseline; independent domain review is still needed.
- `q038` needs human review: the Hindi answer states the general rule about reliable
  eyewitnesses despite a missing firearm, then declines to confirm a particular case's
  outcome. The judge penalizes that caveat, although the question asks whether a sentence
  can stand and the rubric says not to require incidental reference details. The raw
  verdict is preserved; this may reflect excessive judge strictness rather than a material
  error in the main answer. Any adjudicated score should be reported separately.
- The label set needs an evidence audit. In particular, `q001` lists two gold judgments
  with different degrees of support for its full answer. Returning only Vihaan Kumar earns
  0.5 document recall even though the passage addressing the written requirement is
  missing. Its short evidence field also does not quote the full written-grounds rule.
  Labels were left unchanged to preserve this comparison.
- Dataset validation finds the evidence quote for all 40 answerable questions, but 30
  are present only in reporter headnotes and 10 in court text. Finding the quoted text
  checks provenance, not whether it supports every material qualification of the gold
  answer. Prefer court-text evidence in a later, separately versioned label audit.
- This experiment measures reference correctness and abstention. It does not give a
  separate citation-entailment or complete legal-authority assessment.

### Reproduce and verify

From the repository root, with the corpus and embeddings already ingested and
`OPENAI_API_KEY` configured in the ignored `.env` file:

```bash
docker compose up -d
uv run python -m evals.check
HF_HUB_OFFLINE=1 uv run --env-file .env python -m evals.run_eval \
  --config evals/configs/baseline.yaml \
  --answer-provider openai --answer-model gpt-6-luna \
  --judge-provider openai --judge-model gpt-6-luna \
  --output evals/results/baseline_NEXT.json
uv run python -m evals.cost evals/results/baseline_NEXT.json
```

Use a new output filename for a fresh experiment. If interrupted, repeat the same command
and append `--resume`; completed stages are preserved. Repeating a completed run with
`--resume` prints its scores without making new API calls. `--reuse-from` is useful for
controlled follow-up experiments but was not used for B0.

In this session the runner was launched using the existing `.venv/bin/python`, with a
Python launcher loading the allowed API/Qdrant/embedding keys from `.env` into the process
environment and setting `HF_HUB_OFFLINE=1`; its module arguments match those above. Keys
were not printed or written to the result artifacts.

#### Reproducing B0 from its config, 2026-12-18

Chunker, chunk size and overlap, embedding model and revision, Qdrant collection, and both
retrieval depths now come from a YAML pipeline config instead of module constants.
`baseline.yaml` holds B0's values. It is the default, so `--config` above changes nothing;
it is spelled out so the command names its pipeline. Checked without API calls:

| Check | Result |
| --- | --- |
| `ingest.chunk --config evals/configs/baseline.yaml` | 1,893 chunks, SHA-256 `2489f8a5…`: byte-identical to B0's corpus |
| `ingest.embed --config …` | Nothing to embed; Qdrant 0 upserted, 0 deleted |
| `run_eval --retrieval-only --config …` | Same ranked chunk IDs for 50/50 questions; scores identical; recall@5 86.25%, recall@10 93.75% |
| Its run settings | Retrieval settings equal to B0's; `tests/test_run_eval.py` checks all the others |
| `evals.run --config …` vs `dense.json` | 0 questions moved; gold hit@5 35/40, MRR 0.89 |

Answers and verdicts were not regenerated. The config doesn't affect those stages, and
model output varies between runs (see `q038` above), so a rerun could not show more than
identical retrieval already does.

`ingest.chunk` now writes `chunks.settings.json` beside the chunks. `ingest.embed` and
`run_eval` refuse chunks made with a different chunker or tokenizer than the config's, so a
config with another chunk size can't be scored on B0's chunks by mistake.

To recompute the saved cost report without API calls:

```bash
uv run python -m evals.cost evals/results/baseline_2026-12-13.json \
  > evals/results/baseline_2026-12-13_cost.json
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Validation completed:

- Fresh end-to-end run: all 50 retrievals, 50 answers, and 50 verdicts saved successfully.
- All 50 saved answers were reconstructed and rendered with sources; all 243 citation
  quotations matched exact local sentences in their five supplied passages. This checks
  source pointers and quote integrity, not claim entailment.
- Summary metrics, applicable grade types, token totals, and corpus/question/cost-report
  fingerprints were independently checked against the saved data.
- `evals.check`: all 50 questions pass structural and evidence-location checks.
- `pytest -q`: **152 passed**, including the existing Anthropic generation and CLI tests,
  OpenAI-compatible generation/judging, checkpoint/resume, and cache-aware cost arithmetic.
- Ruff lint and format checks pass for all eight changed/new Python files. Repository-wide
  lint still reports three existing long lines in `ingest/fetch.py`; repository-wide format
  checking also flags that file and a code block in `planning/web_search.md`. Those files
  were left unchanged. No pre-commit hooks were run, per the author's instruction.

The live end-to-end check used the eval entry point with OpenAI flags. `cli.py ask` still
uses the existing Anthropic generator; this experiment did not validate a live Anthropic
call or add an OpenAI switch to that CLI. Its existing tests still pass.

## R1 — MRR and nDCG@10 on the , 2026-12-18

Question: do rank-aware metrics tell us anything about B0's search that hit@k and
recall@k do not? Nothing new was searched or generated. Every number here comes from
the ranks already saved in [baseline_2026-12-13.json](evals/results/baseline_2026-12-13.json)
(top 10) and [dense.json](evals/results/dense.json) (top 50, plus the rank of the
evidence passage). The two files agree on the first gold rank for all 40 answerable
questions.

### What changed in the code

- `evals/metrics.py` now holds `first_gold_rank` and `mrr`, used by both runners.
  Before, `mrr` existed only in `evals/run.py`. It also holds `ndcg_at_k`, with tests.
- `evals/run_eval.py` reports **MRR@10**. It is computed from each run's saved hits, so
  runs saved before this change report it too.
- **nDCG@10 is implemented but not reported.** On this eval set it repeats MRR; see below.

### Definitions

All four are per answerable question, at chunk ranks, then averaged over the 40. A
judgment counts once, however many of its chunks come back.

| Metric | Per question | Asks |
| --- | --- | --- |
| hit@k | 1 if any gold judgment is in the top k, else 0 | Did the model get *something* right? |
| recall@k | gold judgments in the top k / gold judgments listed | Did it get *everything* right? |
| MRR | 1 / rank of the first gold chunk; 0 if absent | How high is the first right result? |
| nDCG@k | DCG / ideal DCG, binary gain | How high are *all* the right results? |

nDCG follows Manning, Raghavan and Schütze, *Introduction to Information Retrieval*,
§8.4, with gain 1 for the first chunk of each gold judgment and 0 for everything else:

```text
DCG@k  = sum over the first chunk of each gold judgment in the top k of 1 / log2(1 + rank)
nDCG@k = DCG@k / DCG@k of the ideal ranking (every gold judgment at the top)
```

With one gold judgment, nDCG@k is simply `1 / log2(1 + rank)` and MRR is `1 / rank`. Both
discount lower ranks, nDCG more gently: rank 2 scores 0.63 vs 0.50, rank 8 scores 0.32 vs
0.13.

### Results

| | Gold judgment | Evidence passage |
| --- | --- | --- |
| hit@5 | 35/40 | 26/40 |
| hit@10 | 38/40 | 31/40 |
| recall@5 | 86.25% | — |
| recall@10 | 93.75% | — |
| MRR@5 | 0.875 | — |
| **MRR@10** | **0.885** | 0.456 |
| MRR@50 | 0.888 | 0.466 |
| nDCG@10 (not reported) | 0.890 | — |

The evidence passage is the first chunk that contains the question's `evidence` quote.

Thirty-four questions score 1 on every judgment metric. The other six:

| Question | Kind | First gold rank | MRR | nDCG@10 | B0 verdict |
| --- | --- | --- | --- | --- | --- |
| q001 | legal_rule | 1 | 1.000 | 0.613 | Wrong answer |
| q004 | legal_rule | 6 | 0.167 | 0.356 | False abstention |
| q030 | case_name | 33 | 0 | 0 | False abstention |
| q034 | citation | 8 | 0.125 | 0.315 | False abstention |
| q035 | citation | 11 | 0 | 0 | False abstention |
| q036 | citation | 8 | 0.125 | 0.315 | False abstention |

MRR@10 by kind: procedure, case_outcome and hindi 1.00; legal_rule 0.95; case_name 0.75;
**citation 0.08**.

### What each metric reveals

**hit@5 vs recall@5: the same, except for q001.** Thirty-nine questions have one gold
judgment, so "any" and "all" coincide. q001 lists two. Vihaan Kumar is at rank 1, and Mihir
Rajesh Shah is not in the top 10. That gives hit@5 = 1 but recall@5 = 0.5: the whole 1.25-point
gap between 87.5% and 86.25%.

**MRR: the judgment is first or nowhere useful.** Every gold judgment that reaches the
top 5 is at rank 1. No question has it at ranks 2–5. So there is no headroom from
reordering within the top 5 at judgment level: the deficit (1 − 0.885) comes entirely from
the five misses. All 30 correctly answered questions have their gold judgment at rank 1;
the 10 failed ones average 0.54. By kind, MRR shows the problem is concentrated in lookups
by exact identifier: citations average 0.08 and case names 0.75, against 0.95 or more for
everything asked in words. That is B0's first failure pattern, and the case for adding BM25.

MRR@10 is slightly kinder than the pipeline deserves. Ranks 6–8 (q004, q034, q036) earn
0.010 of its value, but the answer model only sees the top 5 and abstained on all three.
MRR@5 (0.875) is the stricter number for this pipeline. MRR@50 (0.888) is the one to
watch for a reranker, since anything in the top 50 is something it could promote.

**nDCG@10: nothing new, except on q001.** For the 39 single-gold questions it is a fixed
function of the first gold rank, so it orders questions exactly as MRR does; only the
curve differs. Its gentler discount gives more credit to ranks 6–10, which this pipeline
never shows the model, so it fits worse than MRR here. The one question where it adds
information is q001. MRR gives it a perfect 1.0 and never notices the missing second
judgment; nDCG gives 0.61. That is why it is implemented but not reported.

**The gap the judgment metrics hide: right case, wrong passage.** Judgment MRR is 0.885;
evidence-passage MRR is 0.456. Nine questions have the gold judgment at rank 1 but the
evidence chunk outside the top 5: q001, q002, q005, q011, q017, q024, q031, q039 and q040.
Three of those failed (q001 wrong; q024 and q031 false abstentions); this is B0's second
failure pattern, measured. Treat the passage rank as a proxy, not a label: 30 of the 40
quotes appear only in reporter headnotes, and six of those nine questions were still
answered correctly.

### When nDCG would earn its place

nDCG needs more than one thing per question to rank, and this eval set gives it only one.
It becomes the right metric when either is true:

1. **Several gold judgments are labelled per question.** A legal rule is often laid down
   in more than one case. nDCG rewards finding all of them high up; MRR is satisfied by one.
2. **Relevance is graded.** For example: 2 = the chunk that holds the evidence, 1 = another
   chunk of a gold judgment, 0 = a different judgment. nDCG then measures what the
   evidence-passage rank only approximates, with partial credit that MRR and recall
   cannot give. The reranker step is the natural time to add these labels, since a
   reranker's job is putting the best passage first.

Until then, watch hit@5 (what the model is given), MRR (how high it sits) and hit@50 (what
a reranker could recover), for both the judgment and the evidence passage.

### Limits

- 40 answerable questions: one question can move MRR by up to 0.025. Compare runs
  question by question with `python -m evals.run --compare`; its McNemar test is on
  hit@5, not MRR.
- One retrieval configuration. Search was re-run on 2026-12-18 against the same corpus and
  embedding settings: the top 10 chunk ids matched B0 in order for all 50 questions, and
  `evals.run --compare dense <fresh run>` moved 0 questions (judgment and evidence ranks,
  top 50). Reproducible ranks are not a larger sample; the 40-question limit stands.
- q001's labels need the audit already noted under B0. Its nDCG penalty rests on the
  second gold judgment being required.

### Reproduce

The B0 run is complete, so `--resume` prints its report without searching or calling an
API, and needs neither Qdrant nor an API key. It rewrites the file's stored summary, so
point it at a copy:

```bash
cp evals/results/baseline_2026-12-13.json /tmp/b0.json
uv run python -m evals.run_eval --answer-provider openai --answer-model gpt-6-luna \
  --judge-provider openai --judge-model gpt-6-luna --output /tmp/b0.json --resume
```

This prints `MRR@10: 0.885`. The evidence-passage MRR and hit@k come from the summary in
`evals/results/dense.json` (top 50). The table above recomputes them at 10 from the same
saved ranks.

## R2 — three configs through the config runner, 2026-12-19

`evals/runner.py` runs several pipeline configs end to end and writes one comparison.
This first batch checks the runner and its embedding cache, and tests two ideas from B0's
failure patterns: smaller chunks (pattern 2: the right case, but not its holding) and
letting the answer model read more passages (`q004`: gold judgment at rank 6).

### Configurations

All three use BGE-M3 at B0's revision, dense search, top 10 retrieved, and GPT-6 Luna for
both answers and verdicts, with B0's prompts. Only the named setting changes.

| Config | Changes from B0 | Collection |
| --- | --- | --- |
| [baseline](evals/configs/baseline.yaml) | none | `chunks_bge_m3` |
| [small_chunks](evals/configs/small_chunks.yaml) | chunks of 400 tokens with 50 overlap, not 800 with 100 | `chunks_bge_m3_s400_o50` |
| [answer_k8](evals/configs/answer_k8.yaml) | the answer model reads 8 passages, not 5 | `chunks_bge_m3` (shared) |

### What the cache did

Vectors are now kept per model, keyed by the hash of the chunk's text, and never pruned.
B0's 1,893 vectors were adopted into the new file without re-embedding.

- **baseline**: 1,893 texts, all already saved; nothing embedded.
- **small_chunks**: 3,692 texts. 22 were identical to baseline chunks and came from the
  cache; 3,670 were embedded, in 157 s on the RTX 3050.
- **answer_k8**: shares the baseline's collection, so it was not indexed again.

The batch ran twice: first `--retrieval-only` (free), then without it, resuming the same
run files to add answers and verdicts. The second pass embedded nothing, so
`comparison.md` shows 0 embedded for every config. The counts above are from the first
pass.

The runner's baseline equals B0: identical settings, and the same ranked chunk IDs for all
50 questions.

### Results

From [comparison.md](evals/results/runner_2026-12-19/comparison.md). *Gold seen* is recall
at answer_k: the gold judgment among the passages the answer model read. *Evidence seen*
counts questions where the evidence quote sits whole inside one of those passages.

| Config | Chunks | Recall@5 | Recall@10 | MRR@10 | Gold seen | Evidence seen | Correct | False abstention | Est. cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 1,893 | 86.25% | 93.75% | 0.885 | 86.25% | 26/40 | 28/40 | 8/40 | $0.0620 |
| small_chunks | 3,692 | 91.25% | 95.00% | 0.820 | 91.25% | 21/40 | 29/40 | 5/40 | $0.0490 |
| answer_k8 | 1,893 | 86.25% | 93.75% | 0.885 | 93.75% | 31/40 | 35/40 | 4/40 | $0.0833 |

All three abstained correctly on 10/10 unanswerable questions. The batch cost about
$0.19 in all.

### How much is noise

B0's pipeline has now been run three times with identical retrieval: 31/40 correct
(`gpt6_luna.json`), 30/40 (B0) and 28/40 (this batch). `q002`, `q037` and `q038` change
verdict between those runs with no change to the pipeline. The answer and judge models
alone move the baseline by up to 3 questions, or 7.5 points.

### What it shows

**answer_k8 is a real improvement, and the first one this project has measured.** Against
this batch's baseline it gained 7 questions and lost none (McNemar exact p = 0.016). Three
of the gains, `q002`, `q037` and `q038`, are the unstable questions above, so set them
aside. The other four are explained by what the model now reads:
- `q004`, `q034` and `q036` had their gold judgment at ranks 6–8, which the model now sees;
- `q024`'s gold case fills ranks 1 and 4–8, so three more of its passages are read.

Even 35/40 less the three unstable gains is 32, above every baseline run. The cost is
34% more per run, from the longer prompts. False abstentions halve, from 8 to 4.

**small_chunks shows no clear effect on answers.** It gained 4 and lost 3 (p = 1.0), and
two of its gains are unstable questions. Retrieval moves both ways:
- recall rises (`q004` and `q035` now have their judgment in the top 5);
- MRR falls, so the first gold passage ranks lower on average;
- evidence seen falls from 26 to 21.

That last measure is biased against small chunks: a 400-token chunk splits a long quote
more often, and a split quote no longer counts as seen. It is cheaper, at $0.049, because
the passages are shorter.

### Limits

- 40 answerable questions, one judge model, one run per config. The answer_k8 result is
  the only one with a p-value below 0.05, and that p-value counts three gains that are
  probably noise.
- answer_k8 changes what the model reads, not what search finds. It does not touch the
  misses search causes (`q030`, `q035` are still outside the top 10 at baseline chunk
  size).
- Combining answer_k 8 with smaller chunks was not run.

### Reproduce

```bash
docker compose up -d
HF_HUB_OFFLINE=1 uv run --env-file .env python -m evals.runner \
  evals/configs/baseline.yaml evals/configs/small_chunks.yaml evals/configs/answer_k8.yaml \
  --name runner_2026-12-19 \
  --answer-provider openai --answer-model gpt-6-luna \
  --judge-provider openai --judge-model gpt-6-luna
```

Repeating it in the same results folder prints the saved comparison without new API
calls. Use a new `--name` for a fresh run.

## Post 1 — ready for the author to publish

Publication is manual, per the author's instruction, for Medium, Takovibe, and LinkedIn.
Nothing has been published by the agent. The following draft uses B0's measured results.

### I built a basic RAG. Here's my baseline and the three ways it fails.

I built Crimcite, a question-answering system over 100 Indian Supreme Court criminal
judgments. It splits the documents into 1,893 chunks, embeds them with BGE-M3, retrieves
similar passages from Qdrant, and asks GPT-6 Luna to answer with citations.

Before adding hybrid search or a reranker, I ran a baseline on 50 questions: 40 answerable
from the library and 10 deliberately unsupported by it. The answer model sees five
passages. I save ten search results so I can also measure what just missed the cutoff.

Results:

- Recall@5: **86.25%**.
- Recall@10: **93.75%**.
- Answer correctness: **75% — 30/40**.
- Correct abstention on unsupported questions: **100% — 10/10**.
- False abstention on answerable questions: **20% — 8/40**.

GPT-6 Luna also graded each answer against a reference answer and evidence. These are
automated scores on a small dataset, with the limitations of using the same model for
answering and judging.

Three failure patterns stood out.

**1. A case name or citation can lose to semantic similarity.**

For “What is 2025 INSC 141 about?”, the right judgment did not appear in the first ten
results. Two other citation lookups found the right judgment at rank eight, after the
five-passage context cutoff. The system refused to answer even though the case was in
the library.

**2. Retrieving the right judgment can still miss the answer.**

One question asked whether a person could continue an appeal after their father died.
Chunks from the correct case appeared at ranks one, four, and five. They described the
arguments and the issue before the court, but omitted the decisive holding. The model
said the passages were insufficient. Document recall was perfect for that question;
the answer still failed.

**3. Real citations can accompany a wrong answer.**

One question asked about police failing to provide written grounds of arrest. Search
returned several chunks from a related judgment but missed another gold judgment
addressing the written requirement. The answer repeated a retrieved passage and conflicted
with the reference answer. Its quoted text was real. The evidence selection was incomplete.

This is why I'm tracking retrieval, correctness, and both kinds of abstention separately.
Refusing unsupported questions is useful, but refusing answerable questions is also a
failure. A high document-recall score does not establish that the model received the
passage it needed.

The 50-question run cost an estimated **$0.06165 in model API usage**: $0.05307 for answers
and $0.00858 for judging. That excludes ingestion, local embedding compute, and hosting.
The run took 6 minutes 8 seconds. I saved every answer, verdict, citation, and token-usage
record so the totals can be checked.

One Hindi answer is flagged for human review: it gives the main rule but the judge
penalizes its caveat about the case outcome. I have kept that failed verdict in the raw
75% score rather than silently adjusting it. The earlier run scored 77.5%, which is a
useful reminder that one verdict changes this small correctness set by 2.5 points.

My next experiments will test hybrid retrieval for exact names and citations, reranking
for decisive evidence, and ways to avoid filling the context with repeated passages from
one related case. I'll keep the same evaluation questions for comparisons and audit the
gold evidence separately. Those improvements still need to earn their results.

### Short LinkedIn version

I built a basic RAG. Here's my baseline and the three ways it fails.

Crimcite answers questions over 100 Supreme Court criminal judgments using BGE-M3,
Qdrant, and GPT-6 Luna. I ran 50 questions before improving retrieval.

- Recall@5 / @10: **86.25% / 93.75%**.
- Correct answers: **30/40 (75%)**.
- Correct refusals on unsupported questions: **10/10**.
- False refusals on answerable questions: **8/40**.

Three failures:

1. Exact citations get lost in dense search: the right case can rank eighth or miss
   the top ten entirely.
2. The right judgment's chunks can omit its holding. One question scored perfect
   document recall but still produced a refusal.
3. Real quotations can support an answer that conflicts with the reference when the
   decisive judgment is missing.

Estimated model API cost: **$0.06165**, including the evaluation judge. Ingestion, local
compute, and hosting are excluded. One failed Hindi verdict is flagged for human review;
the raw score is preserved. Every question's retrieved passages, output, and verdict
are saved for inspection.

The scores come from a small dataset and an automated judge using the same model as the
generator. Next: test hybrid retrieval and reranking against these same questions, while
auditing the gold evidence separately.
