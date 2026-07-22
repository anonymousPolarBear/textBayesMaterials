#!/usr/bin/env python3
"""Shared runner for the GPT-2 extension runs.

Generalises ``run_gpt2_reference.run_one`` so the same, byte-identical
pipeline (per-class fine-tune -> held-out perplexity -> KL proxy -> Pinsker
radius -> plug-in error beta_q + generative-classifier accuracy -> two-sided
interval -> 1000-resample stratified bootstrap CIs -> measured GPU costs) can be
driven for:

* Job A -- new datasets (Emotion, Amazon Reviews Full), with optional
  class-stratified train/test subsampling read from the config's ``subsample:``
  block (seeded, sizes documented).
* Job B -- a model-scale ablation on AG News (distilgpt2 / gpt2 / gpt2-medium),
  same recipe, different ``model_name``.
* Job C -- a GPT-2 sample-size sweep on AG News, driven by ``train_fraction``.

Everything reported comes from these runs; nothing is copied from the paper.
All numbers are produced by the seeded reference implementation behind the paper's reported results.

Crash recovery: each class fine-tune is checkpointed by saving its weights +
cost JSON under the gitignored ``results/runs/<raw_key>/model_<label>/``; a
resumed run reloads any class already present and skips retraining. The
eval/metrics/bootstrap phases are fast and rerun from the reloaded models.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from textbayes.bootstrap import bootstrap_pipeline
from textbayes.data import load_dataset
from textbayes.experiment import ExperimentDetail, _predict_with_generative_classifier
from textbayes.metrics import (
    ClassMetric,
    bayes_interval,
    empirical_kl_from_perplexity,
    pinsker_radius,
)
from textbayes.transformer_lm import TransformerLanguageModel

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "results" / "runs"  # gitignored

N_RESAMPLES = 1000
BOOTSTRAP_SEED = 7


def gpt2_model(model_config: dict) -> TransformerLanguageModel:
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


def _load_kwargs(model_config: dict) -> dict:
    return {
        "max_length": int(model_config.get("max_length", 128)),
        "eval_batch_size": int(model_config.get("eval_batch_size", 32)),
        "precision": str(model_config.get("precision", "bf16")),
        "seed": int(model_config.get("seed", 7)),
    }


def _stratified_subsample(
    frame: pd.DataFrame,
    labels: list[str],
    *,
    per_class: int | None = None,
    fraction: float | None = None,
    seed: int = 7,
) -> pd.DataFrame:
    """Class-stratified subsample; per-class count = ``per_class`` or round(fraction * class size).

    Deterministic given ``seed``. When a class has fewer rows than requested,
    the whole class is kept. Rows are drawn without replacement.
    """
    parts = []
    for label in labels:
        rows = frame[frame["label"].astype(str) == label]
        if fraction is not None:
            n = int(round(fraction * len(rows)))
        elif per_class is not None:
            n = int(per_class)
        else:
            n = len(rows)
        n = max(0, min(n, len(rows)))
        if n < len(rows):
            rows = rows.sample(n=n, random_state=seed)
        parts.append(rows)
    return pd.concat(parts).reset_index(drop=True)


def run_experiment_ext(
    short: str,
    config_path: Path,
    *,
    out_dir: Path,
    train_per_class: int | None = None,
    train_fraction: float | None = None,
    test_per_class: int | None = None,
    subsample_seed: int | None = None,
    raw_key: str | None = None,
    paper_interval: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run the full pipeline for one (dataset, model) point. Returns (summary_rows, cost_rows)."""
    config = copy.deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    model_config = config["model"]
    sub = config.get("subsample", {}) or {}
    if subsample_seed is None:
        subsample_seed = int(sub.get("seed", model_config.get("seed", 7)))
    if train_per_class is None and train_fraction is None:
        train_per_class = sub.get("train_per_class")
    if test_per_class is None:
        test_per_class = sub.get("test_per_class")

    raw_key = raw_key or short
    raw_dir = RAW_ROOT / raw_key
    raw_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_dataset(config)
    labels = sorted(train["label"].astype(str).unique())

    n_train_full = len(train)
    n_test_full = len(test)
    if train_fraction is not None:
        train = _stratified_subsample(train, labels, fraction=train_fraction, seed=subsample_seed)
    elif train_per_class is not None:
        train = _stratified_subsample(train, labels, per_class=int(train_per_class), seed=subsample_seed)
    if test_per_class is not None:
        test = _stratified_subsample(test, labels, per_class=int(test_per_class), seed=subsample_seed)

    priors = train["label"].astype(str).value_counts(normalize=True).to_dict()
    priors = {str(k): float(v) for k, v in priors.items()}

    per_class_train = {lbl: int((train["label"].astype(str) == lbl).sum()) for lbl in labels}
    per_class_test = {lbl: int((test["label"].astype(str) == lbl).sum()) for lbl in labels}
    print(
        f"   [data] {short}: labels={labels} train={len(train)}/{n_train_full} "
        f"test={len(test)}/{n_test_full}",
        flush=True,
    )
    print(f"   [data] {short}: per-class train={per_class_train} test={per_class_test}", flush=True)

    # -- FIT phase (checkpointed per class) ---------------------------------
    models: dict[str, TransformerLanguageModel] = {}
    fit_costs: dict[str, dict] = {}
    for label in labels:
        model_dir = raw_dir / f"model_{label}"
        cost_path = raw_dir / f"cost_{label}.json"
        class_train = train.loc[train["label"].astype(str) == label, "text"].astype(str).tolist()
        if model_dir.exists() and cost_path.exists():
            print(f"   [resume] {short} class {label}: reloading saved weights", flush=True)
            models[label] = TransformerLanguageModel.load(model_dir, **_load_kwargs(model_config))
            fit_costs[label] = json.loads(cost_path.read_text(encoding="utf-8"))
            continue
        print(f"   [fit] {short} class {label}: {len(class_train)} docs", flush=True)
        model = gpt2_model(model_config)
        model.fit(class_train)
        model.save(model_dir)
        fit_costs[label] = dict(model.cost_info)
        cost_path.write_text(json.dumps(fit_costs[label], indent=2), encoding="utf-8")
        models[label] = model
        ci = model.cost_info
        print(
            f"      fit {ci['fit_seconds']:.1f}s  peak_alloc "
            f"{ci.get('peak_vram_allocated_bytes', 0) / 1e9:.2f}GB  "
            f"trunc {ci['train_truncation_fraction']:.3f}",
            flush=True,
        )

    # -- EVAL phase ---------------------------------------------------------
    class_metrics: list[ClassMetric] = []
    eval_costs: dict[str, dict] = {}
    for label in labels:
        class_test = test.loc[test["label"].astype(str) == label, "text"].astype(str).tolist()
        t = time.perf_counter()
        ppl, n_tokens, n_docs = models[label].perplexity(class_test)
        eval_seconds = time.perf_counter() - t
        empirical_kl = empirical_kl_from_perplexity(ppl, n_tokens, n_docs)
        class_metrics.append(
            ClassMetric(
                label=label,
                prior=priors[label],
                n_docs=n_docs,
                n_tokens=n_tokens,
                perplexity=ppl,
                empirical_kl=empirical_kl,
                pinsker_radius=pinsker_radius(empirical_kl),
            )
        )
        eval_costs[label] = {
            "eval_perplexity_seconds": float(eval_seconds),
            "eval_truncation_fraction": float(models[label].cost_info.get("eval_truncation_fraction", 0.0)),
        }
        print(
            f"   [eval] {short} class {label}: ppl={ppl:.2f} KL={empirical_kl:.3f} "
            f"radius={pinsker_radius(empirical_kl):.3f} ({eval_seconds:.1f}s)",
            flush=True,
        )

    t = time.perf_counter()
    predictions, beta_q = _predict_with_generative_classifier(test, labels, priors, models)
    clf_seconds = time.perf_counter() - t
    interval = bayes_interval(beta_q, class_metrics)
    accuracy = float((predictions["prediction"].astype(str) == predictions["label"].astype(str)).mean())
    summary = {
        **interval,
        "accuracy": accuracy,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "labels": labels,
    }
    print(
        f"   [summary] {short}: beta_q={beta_q:.4f} radius={interval['radius']:.3f} "
        f"interval=[{interval['lower']:.4f}, {interval['upper']:.4f}] acc={accuracy:.4f} "
        f"(classifier eval {clf_seconds:.1f}s)"
        + (f"  paper {paper_interval}" if paper_interval else ""),
        flush=True,
    )

    predictions.to_csv(raw_dir / "predictions.csv", index=False)
    pd.DataFrame([m.__dict__ for m in class_metrics]).to_csv(raw_dir / "class_metrics.csv", index=False)
    (raw_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -- BOOTSTRAP phase (shared bootstrap harness, no refit) --------------------------
    detail = ExperimentDetail(
        summary=summary,
        class_metrics=class_metrics,
        predictions=predictions,
        labels=labels,
        priors=priors,
    )
    boot = bootstrap_pipeline(config, n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED, detail=detail)
    boot.samples.to_csv(raw_dir / "bootstrap_samples.csv", index=False)
    ci = boot.ci
    print(
        f"   [bootstrap] {short}: beta_q CI=[{ci['beta_q'][0]:.4f}, {ci['beta_q'][1]:.4f}] "
        f"radius CI=[{ci['radius'][0]:.3f}, {ci['radius'][1]:.3f}]",
        flush=True,
    )

    summary_rows = boot.to_summary_rows()
    summary_rows.append(
        {
            "dataset": short,
            "quantity": "accuracy",
            "scope": "overall",
            "point": accuracy,
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n_resamples": N_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "ci_level": boot.ci_level,
            "n_test": int(len(predictions)),
        }
    )
    for row in summary_rows:
        row["dataset"] = short

    # -- COSTS --------------------------------------------------------------
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cost_rows: list[dict] = []
    total_gpu_seconds = 0.0
    for label in labels:
        fc = fit_costs[label]
        ec = eval_costs[label]
        total_gpu_seconds += float(fc.get("fit_seconds", 0.0)) + float(ec.get("eval_perplexity_seconds", 0.0))
        cost_rows.append(
            {
                "dataset": short,
                "scope": label,
                "gpu": gpu_name,
                "model_name": model_config.get("model_name", "gpt2"),
                "n_train_docs": int(fc.get("n_train_docs", 0)),
                "fit_seconds": round(float(fc.get("fit_seconds", 0.0)), 2),
                "eval_perplexity_seconds": round(float(ec.get("eval_perplexity_seconds", 0.0)), 2),
                "peak_vram_allocated_gb": round(float(fc.get("peak_vram_allocated_bytes", 0)) / 1e9, 3),
                "peak_vram_reserved_gb": round(float(fc.get("peak_vram_reserved_bytes", 0)) / 1e9, 3),
                "train_truncation_fraction": round(float(fc.get("train_truncation_fraction", 0.0)), 4),
                "eval_truncation_fraction": round(float(ec.get("eval_truncation_fraction", 0.0)), 4),
                "amp_dtype": fc.get("amp_dtype", ""),
            }
        )
    total_gpu_seconds += clf_seconds
    cost_rows.append(
        {
            "dataset": short,
            "scope": "overall",
            "gpu": gpu_name,
            "model_name": model_config.get("model_name", "gpt2"),
            "n_train_docs": int(len(train)),
            "fit_seconds": round(sum(float(fit_costs[label].get("fit_seconds", 0.0)) for label in labels), 2),
            "eval_perplexity_seconds": round(
                sum(float(eval_costs[label].get("eval_perplexity_seconds", 0.0)) for label in labels), 2
            ),
            "classifier_eval_seconds": round(float(clf_seconds), 2),
            "total_gpu_hours": round(total_gpu_seconds / 3600.0, 4),
            "peak_vram_reserved_gb": round(
                max(float(fit_costs[label].get("peak_vram_reserved_bytes", 0)) for label in labels) / 1e9, 3
            ),
            "peak_vram_allocated_gb": round(
                max(float(fit_costs[label].get("peak_vram_allocated_bytes", 0)) for label in labels) / 1e9, 3
            ),
            "amp_dtype": next(iter(fit_costs.values())).get("amp_dtype", ""),
        }
    )
    return summary_rows, cost_rows
