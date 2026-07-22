#!/usr/bin/env python3
"""Embedding-mediated 1-NN (Cover--Hart) Bayes-error baseline.

Embeds AG News and IMDB documents, estimates the asymptotic 1-NN error R_NN on
the embeddings (reference = train split, queries = test split), and reports the
Cover--Hart bracket on the Bayes error. Tries sentence-transformers first; if the
model cannot be loaded it falls back to TF-IDF + TruncatedSVD, and every output is
labelled with the path actually used.

Everything is seeded (subsample seed 7; SVD random_state seed). Run from the repo
root:

    .venv/bin/python experiments/knn_baseline/run_knn_baseline.py

Raw per-run JSON goes to results/runs/knn_baseline/ (gitignored); the aggregate
CSV experiments/knn_baseline/summary.csv is committed.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import yaml

from textbayes.baselines import run_knn_baseline

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "knn_baseline.yaml"
OUT_CSV = REPO_ROOT / "experiments" / "knn_baseline" / "summary.csv"
RUN_DIR = REPO_ROOT / "results" / "runs" / "knn_baseline"


def dataset_block(entry: dict) -> dict:
    """Translate a datasets[] entry into a config block for load_dataset."""
    return {
        "dataset": {
            "source": entry.get("source", "hf"),
            "name": entry["hf_name"],
            "text_column": entry["text_column"],
            "label_column": entry["label_column"],
            "train_split": entry.get("train_split", "train"),
            "test_split": entry.get("test_split", "test"),
        },
        "split": {"seed": entry.get("seed", 7)},
    }


def main() -> None:
    settings = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for entry in settings["datasets"]:
        short = entry["name"]
        print(f"[run] {short} (method={settings['embedding']['method']})", flush=True)
        cfg = dataset_block(entry)
        local_settings = copy.deepcopy(settings)
        try:
            result = run_knn_baseline(cfg, local_settings)
        except Exception as exc:  # noqa: BLE001 - fall back to TF-IDF on any embedding failure
            if local_settings["embedding"]["method"] == "sentence-transformers":
                print(f"   sentence-transformers path failed ({exc!r}); falling back to tfidf-svd", flush=True)
                local_settings["embedding"]["method"] = "tfidf-svd"
                result = run_knn_baseline(cfg, local_settings)
            else:
                raise
        result = {"dataset": short, **result}
        (RUN_DIR / f"{short}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"   -> method={result['embedding_method']} dim={result['embedding_dim']} "
            f"n_train={result['n_train_used']} n_test={result['n_test_used']} "
            f"R_NN={result['r_nn']:.4f} Bayes in [{result['bayes_lower']:.4f}, {result['bayes_upper']:.4f}] "
            f"(embed {result['embed_seconds']}s, knn {result['knn_seconds']}s)",
            flush=True,
        )
        rows.append(result)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"[done] wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
