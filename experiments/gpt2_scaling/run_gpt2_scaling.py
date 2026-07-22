#!/usr/bin/env python3
"""Model-scale ablation on AG News (distilgpt2 -> gpt2 -> gpt2-medium).

Runs the reference AG News recipe (max_len 128, 1 epoch, seed 7, effective batch 16)
with distilgpt2 (82M) and gpt2-medium (355M; micro-batch 8 x accum 2 to fit the
16 GB card). The trigram and gpt2-base points already exist (n-gram smoke test
tag exp-gpt2-2026-07-17 / gpt2 reference tag exp-gpt2-2026-07-17); this runner
adds the two new scale points so the scaling story reads
trigram -> distilgpt2 -> gpt2 -> gpt2-medium. Seeded reference implementation
behind the paper's reported model-strength ablation.

Run from the repo root:

    .venv/bin/python experiments/gpt2_scaling/run_gpt2_scaling.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2_ext_lib import run_experiment_ext  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "experiments" / "gpt2_scaling"

# (short label, config). gpt2-base is NOT re-run here (cite tag exp-gpt2-2026-07-17).
MODELS = [
    ("ag_news_distilgpt2", REPO_ROOT / "configs" / "ag_news_distilgpt2.yaml"),
    ("ag_news_gpt2medium", REPO_ROOT / "configs" / "ag_news_gpt2medium.yaml"),
]


def main() -> None:
    all_summary: list[dict] = []
    all_costs: list[dict] = []
    for short, config_path in MODELS:
        print(f"[run] {short} (config {config_path.name})", flush=True)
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
