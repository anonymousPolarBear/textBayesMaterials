from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def apply_label_noise(train: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Symmetric label noise on TRAINING labels only.

    Reassigns a fraction ``rate`` of the training rows to a class chosen
    uniformly at random among the *other* classes (seeded, reproducible).
    Returns a copy; the caller must not rely on ``train`` being unchanged.
    Test labels are never touched by this function.
    """
    rate = float(rate)
    if rate <= 0.0:
        return train
    if not 0.0 < rate <= 1.0:
        raise ValueError(f"noise rate must lie in (0, 1]; got {rate}")
    classes = sorted(train["label"].unique(), key=str)
    n_classes = len(classes)
    if n_classes < 2:
        return train
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    labels = list(train["label"])
    n = len(labels)
    n_flip = int(round(rate * n))
    if n_flip <= 0:
        return train
    rng = np.random.default_rng(int(seed))
    flip_idx = rng.choice(n, size=n_flip, replace=False)
    for i in flip_idx:
        current = class_to_idx[labels[i]]
        shift = int(rng.integers(1, n_classes))  # 1..n_classes-1 -> always a different class
        labels[i] = classes[(current + shift) % n_classes]
    noisy = train.copy()
    noisy["label"] = labels
    return noisy


def _maybe_apply_noise(config: dict[str, Any], train: pd.DataFrame) -> pd.DataFrame:
    noise = config.get("noise")
    if not noise:
        return train
    return apply_label_noise(train, rate=noise.get("rate", 0.0), seed=noise.get("seed", 7))


def subsample_train_per_class(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Class-stratified subsample of the TRAINING set to a fraction per class.

    Keeps ``round(fraction * n_class)`` rows (at least one) from every class,
    drawn without replacement with a fixed seed, so the per-class proportions --
    and therefore the class priors -- are preserved. Returns a copy; the caller
    must not rely on ``train`` being unchanged. Test data is never touched here.
    """
    fraction = float(fraction)
    if fraction >= 1.0:
        return train.reset_index(drop=True)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"subsample fraction must lie in (0, 1]; got {fraction}")
    rng = np.random.default_rng(int(seed))
    kept: list[np.ndarray] = []
    for cls in sorted(train["label"].unique(), key=str):
        idx = train.index[train["label"] == cls].to_numpy()
        n_keep = max(1, int(round(fraction * len(idx))))
        n_keep = min(n_keep, len(idx))
        chosen = rng.choice(idx, size=n_keep, replace=False)
        kept.append(chosen)
    keep_idx = np.sort(np.concatenate(kept))
    return train.loc[keep_idx].reset_index(drop=True)


def _maybe_subsample_train(config: dict[str, Any], train: pd.DataFrame) -> pd.DataFrame:
    sub = config.get("train_subsample")
    if not sub:
        return train
    return subsample_train_per_class(train, fraction=sub.get("fraction", 1.0), seed=sub.get("seed", 7))


def load_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = config["dataset"]
    source = dataset.get("source", "local")
    if source == "local":
        frame = _read_local(Path(dataset["path"]))
        text_col = dataset["text_column"]
        label_col = dataset["label_column"]
        frame = frame[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
        split = config.get("split", {})
        train, test = train_test_split(
            frame,
            test_size=split.get("test_size", 0.2),
            random_state=split.get("seed", 7),
            stratify=frame["label"] if frame["label"].nunique() > 1 else None,
        )
        train = _maybe_apply_noise(config, train.reset_index(drop=True))
        train = _maybe_subsample_train(config, train.reset_index(drop=True))
        return train.reset_index(drop=True), test.reset_index(drop=True)
    if source == "hf":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install the Hugging Face extra with pip install -e '.[hf]'") from exc
        loaded = load_dataset(dataset["name"], dataset.get("subset"))
        train_split = dataset.get("train_split", "train")
        test_split = dataset.get("test_split", "test")
        text_col = dataset["text_column"]
        label_col = dataset["label_column"]
        train = loaded[train_split].to_pandas()[[text_col, label_col]]
        test = loaded[test_split].to_pandas()[[text_col, label_col]]
        train = train.rename(columns={text_col: "text", label_col: "label"}).reset_index(drop=True)
        test = test.rename(columns={text_col: "text", label_col: "label"}).reset_index(drop=True)
        train = _maybe_apply_noise(config, train)
        train = _maybe_subsample_train(config, train.reset_index(drop=True))
        return train.reset_index(drop=True), test.reset_index(drop=True)
    raise ValueError(f"Unknown dataset source: {source}")


def _read_local(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported local dataset format: {path}")
