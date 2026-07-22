from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATASETS = {
    "ag": "AG News",
    "imdb": "IMDB",
    "ar": "Amazon Reviews",
    "emo": "Emotion",
    "stack": "Stack Overflow",
    "anomaly": "HDFS Anomaly",
}


def plot_paper_table(input_path: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(input_path, sep="\t")
    written = [
        _plot_perplexity(table, output_dir / "paper_perplexity.png"),
        _plot_bounds(table, "lm", "Language Model Ablation", output_dir / "paper_lm_bounds.png"),
        _plot_bounds(table, "token", "Tokenization Ablation", output_dir / "paper_token_bounds.png"),
        _plot_bounds(table, "size", "Sample Size Ablation", output_dir / "paper_size_bounds.png"),
    ]
    return written


def _plot_perplexity(table: pd.DataFrame, output_path: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for ax, (key, name) in zip(axes.ravel(), DATASETS.items()):
        x_col = f"x_{key}"
        y_col = f"pp_{key}"
        subset = table[[x_col, y_col]].dropna()
        ax.bar(subset[x_col].astype(str), subset[y_col], color="#4c78a8")
        ax.set_title(name)
        ax.set_ylabel("Perplexity")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def _plot_bounds(table: pd.DataFrame, prefix: str, title: str, output_path: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    x_col = f"x_{prefix}"
    for ax, (key, name) in zip(axes.ravel(), DATASETS.items()):
        upper = f"{prefix}_{key}_U"
        lower = f"{prefix}_{key}_L"
        subset = table[[x_col, upper, lower]].dropna()
        ax.fill_between(subset[x_col], subset[lower], subset[upper], color="#b8c2cc", alpha=0.7)
        ax.plot(subset[x_col], subset[upper], color="#d62728", linewidth=1.5, label="Upper")
        ax.plot(subset[x_col], subset[lower], color="#2ca02c", linewidth=1.5, label="Lower")
        ax.set_title(name)
        ax.set_ylabel("Bayes error (%)")
    fig.suptitle(title)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
