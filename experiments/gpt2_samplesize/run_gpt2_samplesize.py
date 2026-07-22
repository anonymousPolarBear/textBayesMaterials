#!/usr/bin/env python3
"""GPT-2 sample-size sweep on AG News (train fractions 10/25/50/100%).

Optional job, run only if Jobs A+B finished well under the time budget. Fine-tunes
class-conditional GPT-2 base on class-stratified fractions of the AG News train set
(seed 7) using the reference AG News recipe, and reports beta_q / perplexity / Pinsker
radius per fraction. The 100% point is re-run here for a self-contained sweep
(it matches the gpt2_reference AG News numbers). Seeded reference
implementation behind the paper's reported ablation.

Run from the repo root:

    .venv/bin/python experiments/gpt2_samplesize/run_gpt2_samplesize.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2_ext_lib import run_experiment_ext  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "experiments" / "gpt2_samplesize"
CONFIG = REPO_ROOT / "configs" / "ag_news_gpt2.yaml"

FRACTIONS = [0.10, 0.25, 0.50, 1.00]


def main() -> None:
    all_summary: list[dict] = []
    all_costs: list[dict] = []
    for frac in FRACTIONS:
        short = f"ag_news_frac{int(round(frac * 100)):03d}"
        print(f"[run] {short} (fraction {frac})", flush=True)
        t = time.time()
        srows, crows = run_experiment_ext(
            short,
            CONFIG,
            out_dir=OUT_DIR,
            train_fraction=frac,
            raw_key=short,
        )
        for r in srows:
            r["train_fraction"] = frac
        for r in crows:
            r["train_fraction"] = frac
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
