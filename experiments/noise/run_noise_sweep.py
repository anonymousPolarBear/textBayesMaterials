#!/usr/bin/env python3
"""Label-noise robustness sweep.

Runs the add-alpha trigram Bayes-error pipeline at several symmetric
label-noise rates on the training set (test labels stay clean) and
aggregates the informative observables into a single CSV.

The interval endpoints are reported for completeness, but for the trigram
estimator the upper bound is clipped at 1.0 (vacuous); the informative
observables are accuracy, beta_q, per-class perplexity, empirical KL, and
the prior-weighted Pinsker radius.

Reproducible: everything is seeded (split seed and noise seed both fixed).
Run from the repo root:

    .venv/bin/python experiments/noise/run_noise_sweep.py
"""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import yaml

from textbayes.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = REPO_ROOT / "experiments" / "noise" / "summary.csv"

NOISE_RATES = [0.0, 0.05, 0.1, 0.2, 0.3]
NOISE_SEED = 7  # matches the split seed default (configs/*_ngram.yaml)

DATASETS = [
    ("ag_news", REPO_ROOT / "configs" / "ag_news_ngram.yaml"),
    ("imdb", REPO_ROOT / "configs" / "imdb_ngram.yaml"),
]


def run_one(short: str, base_config_path: Path, rate: float) -> dict:
    config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    config = copy.deepcopy(config)
    config["noise"] = {"rate": rate, "seed": NOISE_SEED}
    out_dir = REPO_ROOT / "results" / "runs" / "noise" / f"{short}_noise{rate}"
    config["output"] = str(out_dir)

    summary = run_experiment(config)
    metrics = pd.read_csv(out_dir / "class_metrics.csv")
    per_class = ";".join(
        f"{row.label}:{row.perplexity:.2f}" for row in metrics.itertuples(index=False)
    )
    return {
        "dataset": config["dataset"]["name"],
        "noise_rate": rate,
        "noise_seed": NOISE_SEED,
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
    }


def main() -> None:
    rows = []
    for short, base_config_path in DATASETS:
        for rate in NOISE_RATES:
            print(f"[run] {short} noise_rate={rate}", flush=True)
            row = run_one(short, base_config_path, rate)
            print(
                f"   -> acc={row['accuracy']:.4f} beta_q={row['beta_q']:.4f} "
                f"mean_ppl={row['mean_perplexity']:.1f} mean_kl={row['mean_empirical_kl']:.2f} "
                f"radius={row['pinsker_radius']:.3f} interval=[{row['lower']},{row['upper']}]",
                flush=True,
            )
            rows.append(row)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"[done] wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
