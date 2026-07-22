import pytest

from textbayes.metrics import ClassMetric, bayes_interval, empirical_kl_from_perplexity


def test_empirical_kl_is_clipped() -> None:
    assert empirical_kl_from_perplexity(perplexity=1.01, n_tokens=3, n_docs=100) == 0.0


def test_bayes_interval_uses_weighted_radius() -> None:
    metrics = [
        ClassMetric("a", 0.25, 10, 100, 5.0, 0.08, 0.2),
        ClassMetric("b", 0.75, 10, 100, 5.0, 0.08, 0.4),
    ]
    interval = bayes_interval(0.5, metrics)
    assert interval["radius"] == pytest.approx(0.35)
    assert interval["lower"] == pytest.approx(0.15)
    assert interval["upper"] == pytest.approx(0.85)
