"""Nonparametric bootstrap confidence intervals for the Bayes-error pipeline.

The pipeline fits class-conditional n-gram language models on the training
split and reports several test-set quantities: per-class held-out perplexity,
the plug-in empirical KL proxy, the (per-class and prior-weighted) Pinsker
radius, the plug-in classifier error ``beta_q``, and the resulting two-sided
Bayes-error interval. All of these except ``beta_q`` are functions of the
held-out *test* documents, so their sampling uncertainty can be quantified by
resampling the test set.

This module implements a stratified nonparametric bootstrap: the fitted models
and the class priors (both estimated from the training split) are held fixed,
and the test documents are resampled with replacement *within each class* so
that the per-class document counts match the original test set. For each
resample every downstream quantity is recomputed and a percentile 95%
confidence interval is formed across resamples.

Because the models are fixed, the per-document held-out log-probabilities are
computed once (via :func:`textbayes.experiment.run_experiment_detailed`) and
the resampling loop only re-aggregates cached arrays -- so 1000 resamples cost
a fraction of a single pipeline pass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .experiment import run_experiment_detailed
from .metrics import empirical_kl_from_perplexity, pinsker_radius

# Quantities reported at the "overall" scope (one value per resample).
OVERALL_QUANTITIES = (
    "beta_q",
    "radius",
    "lower",
    "upper",
    "mean_perplexity",
    "mean_empirical_kl",
)
# Quantities reported per class.
PER_CLASS_QUANTITIES = ("perplexity", "empirical_kl", "pinsker_radius")


@dataclass
class BootstrapResult:
    dataset: str
    n_resamples: int
    seed: int
    ci_level: float
    labels: list[str]
    priors: dict[str, float]
    n_test: int
    point: dict[str, float]
    ci: dict[str, tuple[float, float]]
    samples: pd.DataFrame = field(repr=False)

    def to_summary_rows(self) -> list[dict[str, Any]]:
        """Flatten into tidy rows for ``summary.csv``.

        One row per (quantity, scope); scope is ``overall`` or a class label.
        """
        rows: list[dict[str, Any]] = []
        for key in sorted(self.point):
            if key.startswith(("perplexity[", "empirical_kl[", "pinsker_radius[")):
                quantity, scope = key[:-1].split("[", 1)
            else:
                quantity, scope = key, "overall"
            lo, hi = self.ci[key]
            rows.append(
                {
                    "dataset": self.dataset,
                    "quantity": quantity,
                    "scope": scope,
                    "point": self.point[key],
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "n_resamples": self.n_resamples,
                    "seed": self.seed,
                    "ci_level": self.ci_level,
                    "n_test": self.n_test,
                }
            )
        return rows


def _class_perplexity(logprob_sum: float, token_sum: float) -> float:
    if token_sum <= 0:
        return float("inf")
    return math.exp(-logprob_sum / token_sum)


def _aggregate(
    labels: list[str],
    priors: dict[str, float],
    class_logprob: dict[str, np.ndarray],
    class_tokens: dict[str, np.ndarray],
    risk: np.ndarray,
) -> dict[str, float]:
    """Compute all reported quantities from (already resampled) per-doc arrays."""
    out: dict[str, float] = {}
    weighted_radius = 0.0
    perplexities = []
    kls = []
    for label in labels:
        lp = class_logprob[label]
        tok = class_tokens[label]
        n_docs = int(lp.shape[0])
        token_sum = float(tok.sum())
        ppl = _class_perplexity(float(lp.sum()), token_sum)
        kl = empirical_kl_from_perplexity(ppl, int(token_sum), n_docs)
        rad = pinsker_radius(kl)
        out[f"perplexity[{label}]"] = ppl
        out[f"empirical_kl[{label}]"] = kl
        out[f"pinsker_radius[{label}]"] = rad
        weighted_radius += priors[label] * rad
        perplexities.append(ppl)
        kls.append(kl)
    beta_q = float(risk.mean()) if risk.size else 0.0
    out["beta_q"] = beta_q
    out["radius"] = weighted_radius
    out["lower"] = max(0.0, beta_q - weighted_radius)
    out["upper"] = min(1.0, beta_q + weighted_radius)
    out["mean_perplexity"] = float(np.mean(perplexities)) if perplexities else float("nan")
    out["mean_empirical_kl"] = float(np.mean(kls)) if kls else float("nan")
    return out


def bootstrap_pipeline(
    config: dict[str, Any],
    n_resamples: int = 1000,
    seed: int = 7,
    ci_level: float = 0.95,
    detail: Any = None,
) -> BootstrapResult:
    """Stratified nonparametric bootstrap over held-out test documents.

    Fits the pipeline once, caches per-document held-out log-probabilities and
    Bayes risks, then resamples the test documents with replacement (stratified
    by class, per-class counts preserved) ``n_resamples`` times, recomputing
    every reported quantity per resample. Returns point estimates (from the
    unresampled full test set) and percentile confidence intervals.

    Pass a precomputed ``detail`` (an :class:`~textbayes.experiment.ExperimentDetail`)
    to reuse an already-run pipeline instead of fitting again. This matters for
    the GPT-2 reference run, where refitting to bootstrap would repeat hours of
    fine-tuning; the resampling only needs the per-document held-out arrays the
    detail already carries.
    """
    if n_resamples < 2:
        raise ValueError("n_resamples must be at least 2")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must lie in (0, 1)")

    if detail is None:
        detail = run_experiment_detailed(config)
    labels = detail.labels
    priors = detail.priors
    preds = detail.predictions

    doc_label = preds["label"].astype(str).to_numpy()
    doc_logprob = preds["own_logprob"].to_numpy(dtype=float)
    doc_tokens = preds["own_tokens"].to_numpy(dtype=float)
    doc_risk = preds["bayes_risk"].to_numpy(dtype=float)

    # Per-class views (contiguous arrays for fast fancy indexing).
    class_idx = {label: np.flatnonzero(doc_label == label) for label in labels}
    class_lp = {label: doc_logprob[class_idx[label]] for label in labels}
    class_tok = {label: doc_tokens[class_idx[label]] for label in labels}
    class_risk = {label: doc_risk[class_idx[label]] for label in labels}

    # Point estimate: the full, unresampled test set.
    point = _aggregate(labels, priors, class_lp, class_tok, doc_risk)

    rng = np.random.default_rng(int(seed))
    records: list[dict[str, float]] = []
    for _ in range(int(n_resamples)):
        res_lp: dict[str, np.ndarray] = {}
        res_tok: dict[str, np.ndarray] = {}
        res_risk_parts = []
        for label in labels:
            n_c = class_lp[label].shape[0]
            if n_c == 0:
                res_lp[label] = class_lp[label]
                res_tok[label] = class_tok[label]
                continue
            take = rng.integers(0, n_c, size=n_c)
            res_lp[label] = class_lp[label][take]
            res_tok[label] = class_tok[label][take]
            res_risk_parts.append(class_risk[label][take])
        res_risk = np.concatenate(res_risk_parts) if res_risk_parts else np.array([])
        records.append(_aggregate(labels, priors, res_lp, res_tok, res_risk))

    samples = pd.DataFrame(records)
    alpha = (1.0 - ci_level) / 2.0
    lo_pct, hi_pct = 100.0 * alpha, 100.0 * (1.0 - alpha)
    ci: dict[str, tuple[float, float]] = {}
    for column in samples.columns:
        values = samples[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            ci[column] = (float("nan"), float("nan"))
        else:
            lo, hi = np.percentile(finite, [lo_pct, hi_pct])
            ci[column] = (float(lo), float(hi))

    return BootstrapResult(
        dataset=str(config.get("dataset", {}).get("name", config.get("output", "unknown"))),
        n_resamples=int(n_resamples),
        seed=int(seed),
        ci_level=float(ci_level),
        labels=labels,
        priors=priors,
        n_test=int(len(preds)),
        point=point,
        ci=ci,
        samples=samples,
    )
