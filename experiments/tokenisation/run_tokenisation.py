#!/usr/bin/env python3
"""Tokenisation ablation for the n-gram Bayes-error estimator.

Compares two tokenisations of the add-alpha n-gram class-conditional language
models on AG News and IMDB:

* the word-tokeniser trigram baseline (order 3, word tokens, alpha 0.1) -- the
  configuration behind the logged clean baselines; re-run here to confirm exact
  reproduction; and
* a character-tokeniser 5-gram (order 5, char tokens, alpha 0.1). Order 5 is the
  standard span for character LMs: it is long enough to cover short function
  words and common morphemes/affixes yet short enough that add-alpha smoothing
  over the small character vocabulary stays well estimated. Alpha and the split
  seed are held at the word-baseline values so tokenisation is the only change.

Both share split seed 7 and the full HF train/test splits. For every
(dataset, tokeniser) we report per-class perplexity, beta_q, clean-test
accuracy, the empirical KL proxy, and the prior-weighted Pinsker radius.

As with the other n-gram studies the two-sided Pinsker interval is vacuous
([0, 1]); the informative observables are beta_q, perplexity, the KL proxy, and
the radius. Everything is seeded and reproducible.

Run from the repo root:

    .venv/bin/python experiments/tokenisation/run_tokenisation.py
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import pandas as pd
import yaml

from textbayes.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = REPO_ROOT / "experiments" / "tokenisation" / "summary.csv"
SPLIT_SEED = 7

# (short, tokeniser tag, config path). The word rows reproduce the logged
# clean baselines; the char rows are the ablation.
RUNS = [
    ("ag_news", "word", REPO_ROOT / "configs" / "ag_news_ngram.yaml"),
    ("ag_news", "char", REPO_ROOT / "configs" / "ag_news_ngram_char.yaml"),
    ("imdb", "word", REPO_ROOT / "configs" / "imdb_ngram.yaml"),
    ("imdb", "char", REPO_ROOT / "configs" / "imdb_ngram_char.yaml"),
]

# Logged clean word-trigram baselines (EXPERIMENT_LOG.md; tag exp-noise-2026-07-13).
WORD_BASELINES = {
    "ag_news": {"accuracy": 0.897763, "beta_q": 0.010463, "radius": 13.48006},
    "imdb": {"accuracy": 0.86376, "beta_q": 0.010108, "radius": 34.36236},
}


def run_one(short: str, tokeniser: str, config_path: Path) -> dict:
    config = copy.deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    out_dir = REPO_ROOT / "results" / "runs" / "tokenisation" / f"{short}_{tokeniser}"
    config["output"] = str(out_dir)

    t0 = time.perf_counter()
    summary = run_experiment(config)
    runtime = time.perf_counter() - t0

    metrics = pd.read_csv(out_dir / "class_metrics.csv")
    per_class = ";".join(
        f"{row.label}:{row.perplexity:.2f}" for row in metrics.itertuples(index=False)
    )
    model = config["model"]
    return {
        "dataset": config["dataset"]["name"],
        "tokenizer": tokeniser,
        "order": int(model["order"]),
        "alpha": float(model["alpha"]),
        "split_seed": SPLIT_SEED,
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
    base = WORD_BASELINES[short]
    for name in ("accuracy", "beta_q", "radius"):
        got = row["pinsker_radius"] if name == "radius" else row[name]
        expected = base[name]
        ok = abs(got - expected) <= max(5e-3, 0.02 * abs(expected))
        flag = "OK" if ok else "MISMATCH"
        print(f"   [{flag}] {short} word {name}: got={got:.6f} logged={expected:.6f}", flush=True)


def main() -> None:
    rows = []
    for short, tokeniser, config_path in RUNS:
        print(f"[run] {short} tokenizer={tokeniser}", flush=True)
        row = run_one(short, tokeniser, config_path)
        print(
            f"   -> acc={row['accuracy']:.4f} beta_q={row['beta_q']:.4f} "
            f"mean_ppl={row['mean_perplexity']:.1f} mean_kl={row['mean_empirical_kl']:.2f} "
            f"radius={row['pinsker_radius']:.3f} interval=[{row['lower']},{row['upper']}] "
            f"({row['runtime_seconds']:.0f}s)",
            flush=True,
        )
        if tokeniser == "word":
            check_reproduction(row, short)
        rows.append(row)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"[done] wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
