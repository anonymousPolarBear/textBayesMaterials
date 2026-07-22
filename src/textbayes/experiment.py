from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import load_dataset
from .language_models import NGramLanguageModel
from .metrics import ClassMetric, bayes_interval, empirical_kl_from_perplexity, pinsker_radius


@dataclass
class ExperimentDetail:
    """Full in-memory result of a pipeline run.

    Exposes everything ``run_experiment`` would write to disk plus the
    per-document held-out quantities that downstream analyses (e.g. the
    bootstrap CI harness) need: each test row carries ``own_logprob`` (the raw
    class-conditional log-probability under the model of its true class) and
    ``own_tokens`` (the token count scored for it). Grouping ``predictions`` by
    ``label`` and forming ``exp(-sum(own_logprob) / sum(own_tokens))`` per class
    reproduces the class perplexities in ``class_metrics`` exactly.
    """

    summary: dict[str, Any]
    class_metrics: list[ClassMetric]
    predictions: pd.DataFrame
    labels: list[str]
    priors: dict[str, float]
    model_costs: dict[str, dict[str, Any]] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def _build_model(model_config: dict[str, Any]) -> Any:
    """Construct the per-class language model for the configured ``kind``.

    ``kind`` defaults to ``ngram`` and the n-gram path is byte-for-byte the same
    as before. ``kind: gpt2`` builds a :class:`TransformerLanguageModel` (the
    artifact's independent reference implementation of the paper's transformer
    path). New estimators plug in here without touching the pipeline body.
    """
    kind = model_config.get("kind", "ngram")
    if kind == "ngram":
        return NGramLanguageModel(
            order=int(model_config.get("order", 3)),
            tokenizer=model_config.get("tokenizer", "word"),
            alpha=float(model_config.get("alpha", 0.1)),
        )
    if kind == "gpt2":
        from .transformer_lm import TransformerLanguageModel

        return TransformerLanguageModel(
            model_name=str(model_config.get("model_name", "gpt2")),
            max_length=int(model_config.get("max_length", 128)),
            epochs=int(model_config.get("epochs", 1)),
            batch_size=int(model_config.get("batch_size", 16)),
            grad_accum=int(model_config.get("grad_accum", 1)),
            learning_rate=float(model_config.get("learning_rate", 5e-5)),
            weight_decay=float(model_config.get("weight_decay", 0.0)),
            warmup_ratio=float(model_config.get("warmup_ratio", 0.0)),
            precision=str(model_config.get("precision", "bf16")),
            seed=int(model_config.get("seed", 7)),
            eval_batch_size=int(model_config.get("eval_batch_size", 32)),
            device=model_config.get("device"),
        )
    raise ValueError(
        f"Unknown model kind {kind!r}. Supported: 'ngram', 'gpt2'. Add new models in _build_model."
    )


def _execute(config: dict[str, Any]) -> ExperimentDetail:
    train, test = load_dataset(config)

    model_config = config.get("model", {})

    labels = sorted(train["label"].astype(str).unique())
    priors = train["label"].astype(str).value_counts(normalize=True).to_dict()
    models: dict[str, Any] = {}
    class_metrics: list[ClassMetric] = []
    model_costs: dict[str, dict[str, Any]] = {}

    for label in labels:
        class_train = train.loc[train["label"].astype(str) == label, "text"].astype(str).tolist()
        class_test = test.loc[test["label"].astype(str) == label, "text"].astype(str).tolist()
        model = _build_model(model_config)
        model.fit(class_train)
        models[label] = model
        ppl_start = time.perf_counter()
        perplexity, n_tokens, n_docs = model.perplexity(class_test)
        ppl_seconds = time.perf_counter() - ppl_start
        empirical_kl = empirical_kl_from_perplexity(perplexity, n_tokens, n_docs)
        class_metrics.append(
            ClassMetric(
                label=label,
                prior=float(priors[label]),
                n_docs=n_docs,
                n_tokens=n_tokens,
                perplexity=perplexity,
                empirical_kl=empirical_kl,
                pinsker_radius=pinsker_radius(empirical_kl),
            )
        )
        cost = dict(getattr(model, "cost_info", {}) or {})
        if cost:
            cost["eval_perplexity_seconds"] = float(ppl_seconds)
            model_costs[label] = cost

    clf_start = time.perf_counter()
    predictions, beta_q = _predict_with_generative_classifier(test, labels, priors, models)
    clf_seconds = time.perf_counter() - clf_start
    interval = bayes_interval(beta_q, class_metrics)
    accuracy = float((predictions["prediction"].astype(str) == predictions["label"].astype(str)).mean())
    summary = {
        **interval,
        "accuracy": accuracy,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "labels": labels,
    }
    timings = {"classifier_eval_seconds": float(clf_seconds)}
    return ExperimentDetail(
        summary=summary,
        class_metrics=class_metrics,
        predictions=predictions,
        labels=labels,
        priors={str(k): float(v) for k, v in priors.items()},
        model_costs=model_costs,
        timings=timings,
    )


def run_experiment(config: dict[str, Any]) -> dict[str, float]:
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)

    detail = _execute(config)

    pd.DataFrame([metric.__dict__ for metric in detail.class_metrics]).to_csv(
        output / "class_metrics.csv", index=False
    )
    detail.predictions.to_csv(output / "predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(detail.summary, indent=2), encoding="utf-8")
    return detail.summary


def run_experiment_detailed(config: dict[str, Any]) -> ExperimentDetail:
    """Run the pipeline and return the full in-memory detail (no files written).

    Backward-compatible companion to :func:`run_experiment`; used by the
    bootstrap CI harness, which needs per-document held-out log-probabilities.
    """
    return _execute(config)


def _predict_with_generative_classifier(
    test: pd.DataFrame,
    labels: list[str],
    priors: dict[str, float],
    models: dict[str, Any],
) -> tuple[pd.DataFrame, float]:
    rows = []
    risks = []
    for _, row in test.iterrows():
        text = str(row["text"])
        true_label = str(row["label"])
        log_scores = []
        per_label_logprob: dict[str, float] = {}
        per_label_tokens: dict[str, int] = {}
        for label in labels:
            log_prob, token_count = models[label].log_probability(text)
            log_scores.append(math.log(priors[label]) + log_prob)
            per_label_logprob[label] = log_prob
            per_label_tokens[label] = token_count
        probs = _softmax(log_scores)
        best_idx = int(np.argmax(probs))
        risks.append(1.0 - float(probs[best_idx]))
        out = {
            "text": text,
            "label": row["label"],
            "prediction": labels[best_idx],
            "bayes_risk": risks[-1],
            "own_logprob": per_label_logprob.get(true_label, float("nan")),
            "own_tokens": per_label_tokens.get(true_label, 0),
        }
        for label, prob in zip(labels, probs):
            out[f"posterior_{label}"] = float(prob)
        rows.append(out)
    return pd.DataFrame(rows), float(np.mean(risks)) if risks else 0.0


def _softmax(log_scores: list[float]) -> np.ndarray:
    scores = np.array(log_scores, dtype=float)
    scores -= np.max(scores)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()
