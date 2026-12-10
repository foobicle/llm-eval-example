#!/usr/bin/env python3
"""Generate the synthetic, seeded LLM-eval result set for study 070 ("Maypl understands your data").

Writes two zstd Parquet files (Polars' default codec) with identical schemas:
  - eval_results.parquet       the hero: small enough to be read whole under nvk-inspect's 16 MiB rows-read cut,
                               so every widget/series/profile figure is complete and honest.
  - eval_results_full.parquet  the big-file beat: millions of rows, charted by nobody; its footer min/max/null/count
                               are exact even past the read cut.

Deterministic: fixed seed -> reproducible, so usr can reshoot. No customer data, neutral model names, no cost column.

Columns (see brief.md):
  ts         timestamp(ms, UTC)    sample time, spanning ~10 nightly runs   time bucket
                                   (a native Parquet TIMESTAMP logical type: nvk-inspect maps it to kind:timestamp,
                                    so `summarize`'s everyMs day-bucket works with nothing configured. Before
                                    foobicle-data 0.1.165 it surfaced as a string (gap 435) and epoch-ms int was
                                    the workaround; the reader is fixed now, so the column is a real timestamp.)
  model      string                model-a / model-b / model-c (neutral)    group-by
  task       string                summarization/qa/code/extraction/classification
  score      float64               quality 0..1                              metric
  latency_ms float64               milliseconds (max = worst-case)           metric
  tokens     int32                 sample size                               alt metric
  passed     bool                  score >= pass threshold                   pass-rate

Usage:  gen_eval.py <out.parquet> <rows> [--runs N] [--seed S]
"""
import argparse, sys, time
import numpy as np
import polars as pl

MODELS = ["model-a", "model-b", "model-c"]
TASKS = ["summarization", "qa", "code", "extraction", "classification"]
# Per-model quality/latency character, so the day-bucketed per-model query shows a real story (not noise):
# model-b is the strongest and slowest; model-a the fastest and weakest; model-c in between.
MODEL_SCORE = {"model-a": 0.78, "model-b": 0.91, "model-c": 0.85}
MODEL_LAT = {"model-a": 220.0, "model-b": 540.0, "model-c": 360.0}
TASK_SCORE = {"summarization": 0.02, "qa": 0.04, "code": -0.06, "extraction": 0.0, "classification": 0.05}
PASS_THRESHOLD = 0.70
DAY_MS = 86_400_000


def generate(rows: int, runs: int, seed: int, anchor_ms: int | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    # ~10 nightly runs, one per day at ~02:00 UTC; samples cluster in a short window after each run starts.
    # Anchor relative to now by default so the frames always show recent days: the newest run is yesterday
    # 02:00 UTC (fully in the past), going back `runs` days. Pass --anchor-ms to pin it for an exact reshoot.
    if anchor_ms is None:
        now = int(time.time() * 1000)
        newest = (now // DAY_MS - 1) * DAY_MS + 2 * 3600 * 1000  # yesterday 02:00 UTC
        anchor_ms = newest - (runs - 1) * DAY_MS
    run_starts = anchor_ms + np.arange(runs) * DAY_MS
    run_idx = rng.integers(0, runs, size=rows)
    # a sample lands within ~90 min of its run start
    ts = run_starts[run_idx] + rng.integers(0, 90 * 60 * 1000, size=rows)

    model = rng.integers(0, len(MODELS), size=rows)
    task = rng.integers(0, len(TASKS), size=rows)
    model_names = np.array(MODELS)[model]
    task_names = np.array(TASKS)[task]

    base_score = np.array([MODEL_SCORE[m] for m in MODELS])[model]
    task_adj = np.array([TASK_SCORE[t] for t in TASKS])[task]
    # slight upward drift over runs (models "improve" across nightly runs) + per-sample noise
    drift = 0.01 * (run_idx / max(runs - 1, 1))
    score = np.clip(base_score + task_adj + drift + rng.normal(0, 0.06, size=rows), 0.0, 1.0)

    base_lat = np.array([MODEL_LAT[m] for m in MODELS])[model]
    # log-normal-ish latency with a heavy tail so max (worst-case) is meaningfully above mean
    latency = base_lat * rng.lognormal(0.0, 0.35, size=rows)

    tokens = rng.integers(180, 4096, size=rows).astype(np.int32)
    passed = score >= PASS_THRESHOLD

    return pl.DataFrame(
        {
            # native Parquet TIMESTAMP(ms, UTC) — a real timestamp column. nvk-inspect (foobicle-data >= 0.1.165)
            # maps the timestamp logical type to kind:timestamp, so summarize's everyMs day-bucket works with
            # nothing configured. (Before 0.1.165 it surfaced as a string, gap 435; epoch-ms int was the workaround.)
            "ts": pl.Series(ts.astype(np.int64), dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")),
            "model": model_names,
            "task": task_names,
            "score": score.astype(np.float64),
            "latency_ms": latency.astype(np.float64),
            "tokens": tokens,
            "passed": passed,
        }
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("rows", type=int)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=70)
    ap.add_argument("--anchor-ms", type=int, default=None,
                    help="epoch-ms of the first nightly run; default anchors relative to now (recent days)")
    a = ap.parse_args()
    df = generate(a.rows, a.runs, a.seed, a.anchor_ms)
    # zstd is Polars' default; state it explicitly so the realistic codec is what the reader must handle.
    df.write_parquet(a.out, compression="zstd")
    print(f"wrote {a.out}: {df.height} rows, {len(df.columns)} cols, schema={dict(df.schema)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
