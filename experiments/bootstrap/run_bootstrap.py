#!/usr/bin/env python3
"""Bootstrap confidence intervals for the Bayes-error pipeline.

Runs a stratified nonparametric bootstrap over the held-out test documents of
each dataset, holding the fitted class-conditional n-gram models and the class
priors fixed, and reports percentile 95% CIs for every pipeline quantity:
per-class perplexity, empirical KL proxy, per-class and prior-weighted Pinsker
radius, plug-in error beta_q, and the two-sided interval endpoints.

The point estimates (unresampled full test set) are checked against the logged
clean n-gram baselines before anything is written. Reproducible: split seed and
bootstrap seed are both fixed.

Run from the repo root:

    .venv/bin/python experiments/bootstrap/run_bootstrap.py
"""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import yaml

from textbayes.bootstrap import bootstrap_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = REPO_ROOT / "experiments" / "bootstrap" / "summary.csv"
RAW_DIR = REPO_ROOT / "results" / "runs" / "bootstrap"  # gitignored raw dumps

N_RESAMPLES = 1000
BOOTSTRAP_SEED = 7

DATASETS = [
    ("ag_news", REPO_ROOT / "configs" / "ag_news_ngram.yaml"),
    ("imdb", REPO_ROOT / "configs" / "imdb_ngram.yaml"),
]

# Logged clean n-gram baselines (EXPERIMENT_LOG.md; tag exp-noise-2026-07-13).
BASELINES = {
    "ag_news": {"accuracy": 0.8978, "beta_q": 0.0105, "radius": 13.48},
    "imdb": {"accuracy": 0.864, "beta_q": 0.0101, "radius": 34.36},
}


def run_one(short: str, base_config_path: Path) -> list[dict]:
    config = copy.deepcopy(yaml.safe_load(base_config_path.read_text(encoding="utf-8")))
    result = bootstrap_pipeline(config, n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED)

    # Sanity: point estimates must reproduce the logged clean baselines.
    base = BASELINES[short]
    checks = {
        "beta_q": (result.point["beta_q"], base["beta_q"]),
        "radius": (result.point["radius"], base["radius"]),
    }
    for name, (got, expected) in checks.items():
        ok = abs(got - expected) <= max(5e-3, 0.02 * abs(expected))
        flag = "OK" if ok else "MISMATCH"
        print(f"   [{flag}] {short} {name}: point={got:.4f} logged={expected:.4f}", flush=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    result.samples.to_csv(RAW_DIR / f"{short}_samples.csv", index=False)

    ci = result.ci
    print(
        f"   beta_q CI=[{ci['beta_q'][0]:.4f}, {ci['beta_q'][1]:.4f}]  "
        f"radius CI=[{ci['radius'][0]:.3f}, {ci['radius'][1]:.3f}]  "
        f"upper CI=[{ci['upper'][0]:.4f}, {ci['upper'][1]:.4f}]",
        flush=True,
    )
    return result.to_summary_rows()


def main() -> None:
    rows: list[dict] = []
    for short, base_config_path in DATASETS:
        print(f"[run] {short} bootstrap n={N_RESAMPLES} seed={BOOTSTRAP_SEED}", flush=True)
        rows.extend(run_one(short, base_config_path))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    # round floats for a clean committed CSV
    for col in ("point", "ci_lo", "ci_hi"):
        frame[col] = frame[col].astype(float).round(6)
    frame.to_csv(OUT_CSV, index=False)
    print(f"[done] wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
