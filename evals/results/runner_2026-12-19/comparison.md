# runner_2026-12-19

Made 2026-12-19T10:31:17+00:00 by `python -m evals.runner`. Answers by `gpt-6-luna`, judged by `gpt-6-luna`.

| Config | Chunks (size/overlap) | Chunks | top_k / answer_k | Recall@5 | Recall@10 | MRR@10 | Gold seen | Evidence seen | Correct | Correct abstention | False abstention | Cost (USD) | Texts cached / embedded |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 800/100 | 1893 | 10 / 5 | 86.25% | 93.75% | 0.885 | 86.25% | 26/40 | 28/40 | 10/10 | 8/40 | 0.0620 | 1893 / 0 |
| small_chunks | 400/50 | 3692 | 10 / 5 | 91.25% | 95.00% | 0.820 | 91.25% | 21/40 | 29/40 | 10/10 | 5/40 | 0.0490 | 3692 / 0 |
| answer_k8 | 800/100 | 1893 | 10 / 8 | 86.25% | 93.75% | 0.885 | 93.75% | 31/40 | 35/40 | 10/10 | 4/40 | 0.0833 | 1893 / 0 |

Recall is over the 40 answerable questions, so one question is 2.5 points. *Gold seen* is recall at answer_k: the gold judgment among the passages the answer model read. *Evidence seen* counts questions whose evidence quote was in one of them. *Texts cached / embedded* is what this run found in the vectors file and what it had to embed; configs sharing a collection show the same index.

Retrieval repeats exactly. Answers and verdicts do not: a question or two moving in *Correct* can be the models varying, not the config.

## small_chunks against baseline

- Gold seen: gained q004, q035; lost none
- Correct: gained q002, q004, q024, q037; lost q022, q027, q028

## answer_k8 against baseline

- Gold seen: gained q004, q034, q036; lost none
- Correct: gained q002, q004, q024, q034, q036, q037, q038; lost none
