#!/usr/bin/env python3
"""GPT-2 reference recipe on two more datasets (Emotion, Amazon Reviews Full).

Extends the GPT-2 reference run to Emotion (dair-ai/emotion, 6 classes,
full train per class, standard test split) and Amazon Reviews Full
(vgaraujov/amazon_review_full, 5 classes, class-stratified subsample of
20,000/class train and 5,000/class test at seed 7). Same fixed configuration,
metrics, bootstrap harness, and cost accounting as the gpt2_reference run.
Seeded reference implementation behind the paper's reported floor estimates.

Run from the repo root:

    .venv/bin/python experiments/gpt2_more_datasets/run_gpt2_more_datasets.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2_ext_lib import run_experiment_ext  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "experiments" / "gpt2_more_datasets"

DATASETS = [
    ("emotion", REPO_ROOT / "configs" / "emotion_gpt2.yaml"),
    ("amazon", REPO_ROOT / "configs" / "amazon_gpt2.yaml"),
]


def main() -> None:
    all_summary: list[dict] = []
    all_costs: list[dict] = []
    for short, config_path in DATASETS:
        print(f"[run] {short} GPT-2 reference (config {config_path.name})", flush=True)
        t = time.time()
        srows, crows = run_experiment_ext(short, config_path, out_dir=OUT_DIR)
        all_summary.extend(srows)
        all_costs.extend(crows)
        print(f"[done] {short} in {time.time() - t:.1f}s", flush=True)

    sframe = pd.DataFrame(all_summary)
    for col in ("point", "ci_lo", "ci_hi"):
        sframe[col] = sframe[col].astype(float).round(6)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sframe.to_csv(OUT_DIR / "summary.csv", index=False)
    pd.DataFrame(all_costs).to_csv(OUT_DIR / "costs.csv", index=False)
    print(f"[written] {OUT_DIR / 'summary.csv'}")
    print(f"[written] {OUT_DIR / 'costs.csv'}")


if __name__ == "__main__":
    main()
