from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassMetric:
    label: str
    prior: float
    n_docs: int
    n_tokens: int
    perplexity: float
    empirical_kl: float
    pinsker_radius: float


def empirical_kl_from_perplexity(perplexity: float, n_tokens: int, n_docs: int) -> float:
    """Paper plug-in KL proxy: log((1/N) * ppl ** (m/N)), clipped at zero."""
    if n_docs <= 0 or n_tokens <= 0 or not math.isfinite(perplexity) or perplexity <= 0:
        return 0.0
    value = (n_tokens / n_docs) * math.log(perplexity) - math.log(n_docs)
    return max(0.0, value)


def pinsker_radius(empirical_kl: float) -> float:
    return math.sqrt(max(empirical_kl, 0.0) / 2.0)


def bayes_interval(beta_q: float, class_metrics: list[ClassMetric]) -> dict[str, float]:
    radius = sum(metric.prior * metric.pinsker_radius for metric in class_metrics)
    return {
        "beta_q": beta_q,
        "radius": radius,
        "lower": max(0.0, beta_q - radius),
        "upper": min(1.0, beta_q + radius),
    }
