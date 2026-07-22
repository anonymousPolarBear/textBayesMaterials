"""Unit tests for the Cover--Hart embedding baseline."""
from __future__ import annotations

import math

import numpy as np
import pytest

from textbayes.baselines import cover_hart_bounds, nn_error, stratified_subsample
import pandas as pd


def test_cover_hart_zero_error() -> None:
    b = cover_hart_bounds(0.0, n_classes=2)
    assert b["lower"] == pytest.approx(0.0)
    assert b["upper"] == pytest.approx(0.0)


def test_cover_hart_bracket_is_ordered() -> None:
    for m in (2, 4, 10):
        for r in (0.01, 0.05, 0.2, 0.4):
            b = cover_hart_bounds(r, n_classes=m)
            assert 0.0 <= b["lower"] <= b["upper"] == pytest.approx(r)


def test_cover_hart_binary_known_value() -> None:
    # Binary (M=2): lower = 0.5 * (1 - sqrt(1 - 2 R_NN)).
    r = 0.18
    b = cover_hart_bounds(r, n_classes=2)
    expected_lower = 0.5 * (1.0 - math.sqrt(1.0 - 2.0 * r))
    assert b["lower"] == pytest.approx(expected_lower)
    assert b["upper"] == pytest.approx(r)


def test_cover_hart_guards_sqrt() -> None:
    # R_NN above (M-1)/M would make the sqrt argument negative; it must be clipped.
    b = cover_hart_bounds(0.9, n_classes=2)  # feasible max for binary is 0.5
    assert math.isfinite(b["lower"])
    assert b["lower"] <= b["upper"]


def test_cover_hart_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        cover_hart_bounds(0.1, n_classes=1)
    with pytest.raises(ValueError):
        cover_hart_bounds(1.5, n_classes=2)


def test_cover_hart_brackets_gaussian_bayes_error() -> None:
    # Two 1-D unit-variance Gaussians with means 0 and d. The Bayes error is
    # Phi(-d/2). The Cover--Hart bracket computed from the empirical 1-NN error
    # should contain that value (up to sampling noise) on a large sample.
    rng = np.random.default_rng(0)
    d = 2.0
    true_bayes = 0.5 * math.erfc((d / 2.0) / math.sqrt(2.0))  # Phi(-d/2)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        half = n // 2
        x0 = rng.normal(0.0, 1.0, size=(half, 1))
        x1 = rng.normal(d, 1.0, size=(half, 1))
        x = np.vstack([x0, x1])
        y = np.array([0] * half + [1] * half)
        return x, y

    train_x, train_y = sample(4000)
    test_x, test_y = sample(4000)
    r_nn = nn_error(train_x, train_y.tolist(), test_x, test_y.tolist())
    b = cover_hart_bounds(r_nn, n_classes=2)
    tol = 0.03
    assert b["lower"] - tol <= true_bayes <= b["upper"] + tol
    # 1-NN error is an upper bound on the Bayes error; sanity-check the ordering.
    assert r_nn >= true_bayes - tol


def test_stratified_subsample_size_and_seed() -> None:
    df = pd.DataFrame({"text": [f"doc {i}" for i in range(200)], "label": [i % 4 for i in range(200)]})
    a = stratified_subsample(df, 40, seed=7)
    b = stratified_subsample(df, 40, seed=7)
    assert len(a) == 40
    assert a.equals(b)  # seeded -> reproducible
    # smaller-than-n request returns everything
    assert len(stratified_subsample(df, 500, seed=7)) == 200
