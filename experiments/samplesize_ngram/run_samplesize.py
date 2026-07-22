#!/usr/bin/env python3
"""Training-set sample-size sweep for the n-gram estimator.

Holds the estimator fixed (add-alpha word trigram, order 3, alpha 0.1, split
seed 7) and subsamples the TRAINING set to {10, 25, 50, 75, 100}% of each class
(class-stratified, seed 7). The held-out test set is full and fixed at every
fraction, so only the amount of training data changes. For each fraction we
report beta_q, clean-test accuracy, mean per-class perplexity, the empirical KL
proxy, and the prior-weighted Pinsker radius.

The 100% row reproduces the logged clean baseline. As with the other n-gram
studies the two-sided Pinsker interval is vacuous ([0, 1]); the informative
observables are beta_q, perplexity, the KL proxy, and the radius.

Reproducible: split seed and subsample seed are both fixed. Run from the repo
root:

    .venv/bin/python experiments/samplesize_ngram/run_samplesize.py
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import pandas as pd
import yaml

from textbayes.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = REPO_ROOT / "experiments" / "samplesize_ngram" / "summary.csv"
SUBSAMPLE_SEED = 7

FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]

DATASETS = [
    ("ag_news", REPO_ROOT / "configs" / "ag_news_ngram.yaml"),
    ("imdb", REPO_ROOT / "configs" / "imdb_ngram.yaml"),
]

# Logged clean word-trigram baselines (full training set = 100%).
BASELINES = {
    "ag_news": {"accuracy": 0.897763, "beta_q": 0.010463, "radius": 13.48006},
    "imdb": {"accuracy": 0.86376, "beta_q": 0.010108, "radius": 34.36236},
}


def run_one(short: str, base_config_path: Path, fraction: float) -> dict:
    config = copy.deepcopy(yaml.safe_load(base_config_path.read_text(encoding="utf-8")))
    config["train_subsample"] = {"fraction": fraction, "seed": SUBSAMPLE_SEED}
    out_dir = REPO_ROOT / "results" / "runs" / "samplesize_ngram" / f"{short}_frac{fraction:.2f}"
    config["output"] = str(out_dir)

    t0 = time.perf_counter()
    summary = run_experiment(config)
    runtime = time.perf_counter() - t0

    metrics = pd.read_csv(out_dir / "class_metrics.csv")
    per_class = ";".join(
        f"{row.label}:{row.perplexity:.2f}" for row in metrics.itertuples(index=False)
    )
    return {
        "dataset": config["dataset"]["name"],
        "fraction": fraction,
        "subsample_seed": SUBSAMPLE_SEED,
        "n_train": summary["n_train"],
        "n_test": summary["n_test"],
        "n_classes": len(summary["labels"]),
        "accuracy": round(float(summary["accuracy"]), 6),
        "beta_q": round(float(summary["beta_q"]), 6),
        "mean_perplexity": round(float(metrics["perplexity"].mean()), 4),
        "per_class_perplexity": per_class,
        "mean_empirical_kl": round(float(metrics["empirical_kl"].mean()), 4),
        "pinsker_radius": round(float(summary["radius"]), 6),
        "lower": round(float(summary["lower"]), 6),
        "upper": round(float(summary["upper"]), 6),
        "runtime_seconds": round(runtime, 1),
    }


def check_reproduction(row: dict, short: str) -> None:
    base = BASELINES[short]
    for name in ("accuracy", "beta_q", "radius"):
        got = row["pinsker_radius"] if name == "radius" else row[name]
        expected = base[name]
        ok = abs(got - expected) <= max(5e-3, 0.02 * abs(expected))
        flag = "OK" if ok else "MISMATCH"
        print(f"   [{flag}] {short} 100% {name}: got={got:.6f} logged={expected:.6f}", flush=True)


def main() -> None:
    rows = []
    for short, base_config_path in DATASETS:
        for fraction in FRACTIONS:
            print(f"[run] {short} fraction={fraction:.2f}", flush=True)
            row = run_one(short, base_config_path, fraction)
            print(
                f"   -> n_train={row['n_train']} acc={row['accuracy']:.4f} "
                f"beta_q={row['beta_q']:.4f} mean_ppl={row['mean_perplexity']:.1f} "
                f"mean_kl={row['mean_empirical_kl']:.2f} radius={row['pinsker_radius']:.3f} "
                f"({row['runtime_seconds']:.0f}s)",
                flush=True,
            )
            if fraction == 1.00:
                check_reproduction(row, short)
            rows.append(row)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"[done] wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
