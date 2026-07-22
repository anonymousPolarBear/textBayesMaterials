"""Unit tests for the GPT-2 reference language model.

These run on CPU and avoid downloading the real ``gpt2`` checkpoint: a small
fake BPE tokenizer and a tiny randomly-initialised GPT-2 config stand in for the
real model, so the interface, truncation policy, scoring math, fine-tune loop,
and pipeline dispatch are all exercised offline.
"""
import math

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from textbayes.experiment import _build_model, run_experiment_detailed
from textbayes.language_models import NGramLanguageModel
from textbayes.transformer_lm import TransformerLanguageModel

VOCAB = 64


class FakeTokenizer:
    """Deterministic word-level stand-in for the GPT-2 BPE tokenizer."""

    def __init__(self, vocab_size: int = VOCAB) -> None:
        self.vocab_size = vocab_size
        self.bos_token_id = vocab_size - 1
        self.eos_token_id = vocab_size - 1
        self.pad_token_id = vocab_size - 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.bos_token = "<bos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [sum(ord(c) for c in w) % (self.vocab_size - 3) for w in str(text).split()]

    def __len__(self) -> int:
        return self.vocab_size

    def save_pretrained(self, directory) -> None:  # pragma: no cover - not exercised
        pass


def _tiny_model() -> GPT2LMHeadModel:
    config = GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=VOCAB, n_positions=64)
    torch.manual_seed(0)
    return GPT2LMHeadModel(config).eval()


def _prepared_lm(max_length: int = 8) -> TransformerLanguageModel:
    """A TransformerLanguageModel wired to the fake tokenizer + tiny model."""
    lm = TransformerLanguageModel(max_length=max_length, device="cpu", precision="fp32")
    lm._tokenizer = FakeTokenizer()
    lm._model = _tiny_model()
    lm._device = torch.device("cpu")
    lm._amp_dtype = None
    return lm


# -- truncation policy -------------------------------------------------------
def test_encode_prepends_bos_and_truncates() -> None:
    lm = TransformerLanguageModel(max_length=5, device="cpu")
    lm._tokenizer = FakeTokenizer()
    short_ids, short_trunc = lm._encode("a b c")
    assert short_ids[0] == lm._bos_id()
    assert len(short_ids) == 1 + 3  # bos + 3 real tokens
    assert short_trunc is False
    long_ids, long_trunc = lm._encode(" ".join(["w"] * 20))
    assert long_trunc is True
    assert len(long_ids) == 1 + 5  # bos + max_length real tokens


# -- interface conformance ---------------------------------------------------
def test_conforms_to_ngram_interface() -> None:
    lm = _prepared_lm()
    for method in ("fit", "log_probability", "perplexity"):
        assert callable(getattr(lm, method))
    logprob, n_tokens = lm.log_probability("some words here")
    assert isinstance(logprob, float)
    assert isinstance(n_tokens, int)
    ppl, total_tokens, total_docs = lm.perplexity(["some words here", "more"])
    assert isinstance(ppl, float) and total_docs == 2 and total_tokens > 0


def test_token_count_equals_real_tokens_after_truncation() -> None:
    lm = _prepared_lm(max_length=4)
    _, n_tokens = lm.log_probability("one two three four five six")  # 6 words, cap 4
    assert n_tokens == 4


def test_log_probability_matches_manual_scoring() -> None:
    lm = _prepared_lm(max_length=8)
    tok = lm._tokenizer
    text = "alpha beta gamma delta"
    ids = tok.encode(text)
    seq = [tok.bos_token_id] + ids
    with torch.no_grad():
        logits = lm._model(torch.tensor([seq])).logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    manual = sum(log_probs[0, t, seq[t + 1]].item() for t in range(len(seq) - 1))
    got, n_tokens = lm.log_probability(text)
    assert got == pytest.approx(manual, abs=1e-4)
    assert n_tokens == len(ids)


def test_batched_scoring_is_order_invariant() -> None:
    lm = _prepared_lm()
    a = lm.log_probability("repeatable text here")[0]
    batch = lm.log_probabilities(["repeatable text here", "short", "repeatable text here"])
    assert batch[0][0] == pytest.approx(a, abs=1e-4)
    assert batch[0][0] == pytest.approx(batch[2][0], abs=1e-4)


def test_perplexity_reconstructs_from_document_logprobs() -> None:
    lm = _prepared_lm()
    docs = ["first document text", "second one is longer than first", "third"]
    ppl, total_tokens, total_docs = lm.perplexity(docs)
    per_doc = lm.log_probabilities(docs)
    tot_lp = sum(lp for lp, _ in per_doc)
    tot_tok = sum(n for _, n in per_doc)
    assert ppl == pytest.approx(math.exp(-tot_lp / tot_tok), rel=1e-6)
    assert total_tokens == tot_tok and total_docs == len(docs)


# -- fine-tune loop (offline, monkeypatched checkpoint) ----------------------
def test_fit_runs_and_records_cost_info(monkeypatch) -> None:
    import transformers

    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *a, **k: _tiny_model().train()),
    )
    lm = TransformerLanguageModel(
        max_length=4, epochs=2, batch_size=2, device="cpu", precision="fp32", seed=7
    )
    lm._tokenizer = FakeTokenizer()
    texts = ["word one two three four five", "short doc", "another training document here", "x y"]
    lm.fit(texts)
    assert lm._model is not None
    assert lm.cost_info["n_train_docs"] == 4
    assert lm.cost_info["fit_seconds"] > 0.0
    # one doc ("word one two three four five" -> 6 tokens) is truncated at max_length 4
    assert lm.cost_info["train_truncated_docs"] == 1
    assert lm.cost_info["train_truncation_fraction"] == pytest.approx(0.25)
    # scoring works after fit
    logprob, n_tokens = lm.log_probability("training document")
    assert math.isfinite(logprob) and n_tokens == 2


def test_scoring_before_fit_raises() -> None:
    lm = TransformerLanguageModel(device="cpu")
    lm._tokenizer = FakeTokenizer()
    with pytest.raises(RuntimeError):
        lm.log_probability("anything")


# -- pipeline dispatch wiring ------------------------------------------------
def test_build_model_dispatch() -> None:
    assert isinstance(_build_model({"kind": "ngram"}), NGramLanguageModel)
    gpt2 = _build_model(
        {"kind": "gpt2", "max_length": 200, "epochs": 3, "batch_size": 4, "grad_accum": 2}
    )
    assert isinstance(gpt2, TransformerLanguageModel)
    assert gpt2.max_length == 200 and gpt2.epochs == 3
    assert gpt2.batch_size == 4 and gpt2.grad_accum == 2


def test_build_model_defaults_to_ngram() -> None:
    assert isinstance(_build_model({}), NGramLanguageModel)


def test_build_model_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model kind"):
        _build_model({"kind": "does-not-exist"})


def test_ngram_pipeline_still_works(tmp_path) -> None:
    """kind=ngram path is unchanged and produces the usual detail fields."""
    rng = np.random.default_rng(0)
    pos = ["good", "great", "love", "nice"]
    neg = ["bad", "awful", "hate", "poor"]
    rows = []
    for _ in range(30):
        rows.append({"text": " ".join(rng.choice(pos, 5)), "label": "pos"})
        rows.append({"text": " ".join(rng.choice(neg, 5)), "label": "neg"})
    path = tmp_path / "toy.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    config = {
        "dataset": {"source": "local", "path": str(path), "text_column": "text", "label_column": "label"},
        "split": {"test_size": 0.5, "seed": 7},
        "model": {"kind": "ngram", "order": 3, "tokenizer": "word", "alpha": 0.1},
        "output": str(tmp_path / "out"),
    }
    detail = run_experiment_detailed(config)
    assert {"beta_q", "radius", "lower", "upper", "accuracy"} <= set(detail.summary)
    assert detail.model_costs == {}  # n-gram carries no GPU cost info
