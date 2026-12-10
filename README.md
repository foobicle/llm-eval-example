# llm-eval-example

A tiny, reproducible example that runs a nightly LLM-evaluation suite and writes its per-sample
results as **Parquet** — the kind of data an eval harness naturally produces.

The `eval` job generates a **synthetic, seeded** result set (fixed RNG seed, so every run is
reproducible) and writes two zstd-compressed Parquet files to `.foobicle/`:

| file | rows | role |
|---|---|---|
| `eval_results.parquet` | 250,000 | the full nightly result set, read whole |
| `eval_results_full.parquet` | 2,000,000 | a larger run, to show exact column stats at scale |

Columns: `ts` (timestamp), `model` (`model-a/b/c`, neutral placeholders), `task`
(`summarization`/`qa`/`code`/`extraction`/`classification`), `score` (0–1), `latency_ms`,
`tokens` (int), `passed` (bool).

This is **example data** — not a real benchmark, not real model names, no accuracy claim.

## Run locally

```
pip install -r requirements.txt
python gen_eval.py .foobicle/eval_results.parquet 250000
python gen_eval.py .foobicle/eval_results_full.parquet 2000000
```
