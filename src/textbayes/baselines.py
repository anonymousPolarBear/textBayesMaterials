"""Embedding-mediated 1-NN (Cover--Hart) Bayes-error baseline.

This module implements a *prior-estimator* baseline: a nearest-neighbour
Bayes-error bracket computed on a fixed vector embedding of the documents.
It exists to place the paper's perplexity-based framework beside a classical
estimator, not to replace it.

Pipeline:
    1. Embed each document into a fixed-dimensional vector (sentence-transformers
       if available, else a TF-IDF + TruncatedSVD fallback).
    2. Estimate the asymptotic 1-NN error R_NN on the embeddings (reference =
       train split, queries = test split).
    3. Convert R_NN into a bracket on the Bayes error R* via the Cover--Hart
       inequalities.

Cover--Hart bounds (T. M. Cover and P. E. Hart, "Nearest Neighbor Pattern
Classification", IEEE Trans. Information Theory 13(1):21--27, 1967). For an
M-class problem the asymptotic 1-NN error R_NN and the Bayes error R* satisfy

        R* <= R_NN <= R* * (2 - (M / (M-1)) * R*).

The right inequality is a quadratic in R*; solving it for its smaller root gives
a lower bound on R* in terms of the measurable R_NN:

        R* >= ((M-1)/M) * (1 - sqrt(1 - (M/(M-1)) * R_NN)),

and the left inequality gives the upper bound R* <= R_NN. So R* lies in

        [ ((M-1)/M)(1 - sqrt(1 - (M/(M-1)) R_NN)),  R_NN ].

MANDATORY caveat (see the appendix draft): a deterministic embedding phi is a
function of the raw text, so by the data-processing inequality the Bayes error in
embedding space is >= the Bayes error on raw text. These Cover--Hart numbers
therefore bound the *embedding-space* classification problem and relate only
conservatively (as an over-estimate of achievable separability, i.e. a looser
handle) to the paper's raw-text Bayes-error quantity. The estimator also gives no
per-class diagnostics and is tied to a specific embedding choice, unlike the
perplexity-based framework.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from .data import load_dataset


def cover_hart_bounds(r_nn: float, n_classes: int) -> dict[str, float]:
    """Bracket the Bayes error R* from a 1-NN error estimate R_NN.

    Returns a dict with keys ``r_nn``, ``lower`` and ``upper`` such that
    ``lower <= R* <= upper``. See the module docstring for the derivation and
    the Cover & Hart (1967) reference. The sqrt argument is clipped at 0 to
    stay well defined when R_NN exceeds the feasible range (M-1)/M.
    """
    r_nn = float(r_nn)
    if n_classes < 2:
        raise ValueError(f"n_classes must be at least 2; got {n_classes}")
    if not 0.0 <= r_nn <= 1.0:
        raise ValueError(f"r_nn must lie in [0, 1]; got {r_nn}")
    m = float(n_classes)
    ratio = m / (m - 1.0)  # M / (M-1)
    sqrt_arg = 1.0 - ratio * r_nn
    sqrt_arg = max(0.0, sqrt_arg)  # guard: R_NN can exceed (M-1)/M for a poor estimate
    lower = ((m - 1.0) / m) * (1.0 - math.sqrt(sqrt_arg))
    upper = r_nn  # R* <= R_NN
    lower = min(lower, upper)  # numerical safety; the bracket must be ordered
    return {"r_nn": r_nn, "lower": float(lower), "upper": float(upper)}


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def embed_documents(
    train_texts: list[str],
    test_texts: list[str],
    method: str,
    model_name: str,
    svd_components: int,
    seed: int,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Embed train and test documents into L2-normalised vectors.

    method="sentence-transformers": encode with the given SBERT model.
    method="tfidf-svd": fit TF-IDF + TruncatedSVD on the train texts only,
    then transform both splits.

    Returns ``(train_emb, test_emb, meta)`` where ``meta`` records the path
    actually used and the embedding dimension.
    """
    if method == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu")
        train_emb = model.encode(
            train_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        test_emb = model.encode(
            test_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        meta = {
            "embedding_method": "sentence-transformers",
            "embedding_model": model_name,
            "embedding_dim": int(train_emb.shape[1]),
        }
        return train_emb.astype(np.float64), test_emb.astype(np.float64), meta

    if method == "tfidf-svd":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.95)
        train_tfidf = vectorizer.fit_transform(train_texts)
        test_tfidf = vectorizer.transform(test_texts)
        n_features = train_tfidf.shape[1]
        n_components = int(min(svd_components, max(2, n_features - 1)))
        svd = TruncatedSVD(n_components=n_components, random_state=int(seed))
        train_emb = _l2_normalize(svd.fit_transform(train_tfidf))
        test_emb = _l2_normalize(svd.transform(test_tfidf))
        meta = {
            "embedding_method": "tfidf-svd",
            "embedding_model": f"tfidf+truncatedsvd({n_components})",
            "embedding_dim": int(train_emb.shape[1]),
        }
        return train_emb.astype(np.float64), test_emb.astype(np.float64), meta

    raise ValueError(f"Unknown embedding method: {method}")


def nn_error(
    train_emb: np.ndarray,
    train_labels: list[Any],
    test_emb: np.ndarray,
    test_labels: list[Any],
    metric: str = "euclidean",
) -> float:
    """Asymptotic 1-NN error: fit a 1-NN classifier on the train embeddings and
    return its misclassification rate on the held-out test embeddings.
    """
    clf = KNeighborsClassifier(n_neighbors=1, metric=metric, algorithm="brute")
    clf.fit(train_emb, np.asarray(train_labels))
    predictions = clf.predict(test_emb)
    truth = np.asarray(test_labels)
    return float(np.mean(predictions != truth))


def stratified_subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Return a seeded, class-stratified subsample of size <= n."""
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    stratify = df["label"] if df["label"].nunique() > 1 else None
    subset, _ = train_test_split(
        df, train_size=int(n), random_state=int(seed), stratify=stratify
    )
    return subset.reset_index(drop=True)


def run_knn_baseline(dataset_config: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Run the embedding-mediated Cover--Hart baseline on one dataset.

    ``dataset_config`` is a config block consumed by :func:`load_dataset`.
    ``settings`` carries the embedding / subsample / knn options.
    """
    sub = settings["subsample"]
    emb = settings["embedding"]
    knn = settings.get("knn", {})

    train, test = load_dataset(dataset_config)
    n_train_full, n_test_full = len(train), len(test)
    train = stratified_subsample(train, sub["n_train"], sub["seed"])
    test = stratified_subsample(test, sub["n_test"], sub["seed"])

    train_labels = train["label"].astype(str).tolist()
    test_labels = test["label"].astype(str).tolist()
    n_classes = len(set(train_labels) | set(test_labels))

    t0 = time.time()
    train_emb, test_emb, meta = embed_documents(
        train["text"].astype(str).tolist(),
        test["text"].astype(str).tolist(),
        method=emb["method"],
        model_name=emb.get("model_name", ""),
        svd_components=int(emb.get("svd_components", 300)),
        seed=int(sub["seed"]),
        batch_size=int(emb.get("batch_size", 64)),
    )
    embed_seconds = time.time() - t0

    t1 = time.time()
    r_nn = nn_error(
        train_emb, train_labels, test_emb, test_labels, metric=knn.get("metric", "euclidean")
    )
    knn_seconds = time.time() - t1

    bounds = cover_hart_bounds(r_nn, n_classes)
    return {
        **meta,
        "n_classes": n_classes,
        "n_train_full": n_train_full,
        "n_test_full": n_test_full,
        "n_train_used": int(len(train)),
        "n_test_used": int(len(test)),
        "subsample_seed": int(sub["seed"]),
        "r_nn": round(bounds["r_nn"], 6),
        "bayes_lower": round(bounds["lower"], 6),
        "bayes_upper": round(bounds["upper"], 6),
        "embed_seconds": round(embed_seconds, 2),
        "knn_seconds": round(knn_seconds, 2),
    }
