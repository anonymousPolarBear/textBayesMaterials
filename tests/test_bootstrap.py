import math

import numpy as np
import pandas as pd
import pytest

from textbayes.bootstrap import bootstrap_pipeline
from textbayes.experiment import run_experiment, run_experiment_detailed


def _write_dataset(tmp_path, n_per_class: int = 40) -> str:
    """A tiny two-class corpus with distinct vocabularies (finite perplexities)."""
    rng = np.random.default_rng(0)
    pos_words = ["good", "great", "excellent", "love", "wonderful", "nice"]
    neg_words = ["bad", "terrible", "awful", "hate", "poor", "worst"]
    rows = []
    for _ in range(n_per_class):
        rows.append({"text": " ".join(rng.choice(pos_words, size=6)), "label": "pos"})
        rows.append({"text": " ".join(rng.choice(neg_words, size=6)), "label": "neg"})
    path = tmp_path / "toy.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _config(tmp_path, path: str) -> dict:
    return {
        "dataset": {
            "source": "local",
            "path": path,
            "text_column": "text",
            "label_column": "label",
        },
        "split": {"test_size": 0.5, "seed": 7},
        "model": {"kind": "ngram", "order": 3, "tokenizer": "word", "alpha": 0.1},
        "output": str(tmp_path / "out"),
    }


def test_detail_exposes_per_document_logprobs(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    detail = run_experiment_detailed(config)
    assert {"own_logprob", "own_tokens", "bayes_risk"} <= set(detail.predictions.columns)
    assert detail.predictions["own_tokens"].gt(0).all()
    assert np.isfinite(detail.predictions["own_logprob"].to_numpy()).all()


def test_per_class_perplexity_reconstructs_from_per_document(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    detail = run_experiment_detailed(config)
    metric_ppl = {m.label: m.perplexity for m in detail.class_metrics}
    grouped = detail.predictions.groupby("label")
    for label, group in grouped:
        reconstructed = math.exp(-group["own_logprob"].sum() / group["own_tokens"].sum())
        assert reconstructed == pytest.approx(metric_ppl[str(label)], rel=1e-9)


def test_run_experiment_still_returns_summary_and_writes(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    summary = run_experiment(config)
    assert {"beta_q", "radius", "lower", "upper", "accuracy"} <= set(summary)
    out = tmp_path / "out"
    assert (out / "class_metrics.csv").exists()
    assert (out / "predictions.csv").exists()
    # per-document log-probs are persisted for downstream analysis
    preds = pd.read_csv(out / "predictions.csv")
    assert "own_logprob" in preds.columns


def test_bootstrap_point_matches_pipeline(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    detail = run_experiment_detailed(config)
    result = bootstrap_pipeline(config, n_resamples=200, seed=7)
    for key in ("beta_q", "radius", "lower", "upper"):
        assert result.point[key] == pytest.approx(detail.summary[key], rel=1e-9, abs=1e-12)
    metric_ppl = {m.label: m.perplexity for m in detail.class_metrics}
    for label, ppl in metric_ppl.items():
        assert result.point[f"perplexity[{label}]"] == pytest.approx(ppl, rel=1e-9)


def test_bootstrap_is_reproducible(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    a = bootstrap_pipeline(config, n_resamples=200, seed=7)
    b = bootstrap_pipeline(config, n_resamples=200, seed=7)
    c = bootstrap_pipeline(config, n_resamples=200, seed=8)
    assert a.ci["beta_q"] == b.ci["beta_q"]
    assert a.ci["radius"] == b.ci["radius"]
    # a different seed should move at least one interval
    assert a.ci["beta_q"] != c.ci["beta_q"] or a.ci["radius"] != c.ci["radius"]


def test_bootstrap_ci_structure(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    result = bootstrap_pipeline(config, n_resamples=200, seed=7)
    assert len(result.samples) == 200
    assert set(result.ci) == set(result.point)
    for key, (lo, hi) in result.ci.items():
        assert lo <= hi, key
    # point estimate lies within its own percentile interval for the headline stats
    for key in ("beta_q", "radius"):
        lo, hi = result.ci[key]
        assert lo <= result.point[key] <= hi


def test_summary_rows_cover_expected_quantities(tmp_path) -> None:
    config = _config(tmp_path, _write_dataset(tmp_path))
    result = bootstrap_pipeline(config, n_resamples=100, seed=7)
    rows = result.to_summary_rows()
    quantities = {(r["quantity"], r["scope"]) for r in rows}
    assert ("beta_q", "overall") in quantities
    assert ("radius", "overall") in quantities
    assert ("perplexity", "pos") in quantities
    assert ("perplexity", "neg") in quantities
    for r in rows:
        assert r["ci_lo"] <= r["ci_hi"]
