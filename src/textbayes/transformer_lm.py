"""Class-conditional GPT-2 language model for the Bayes-error pipeline.

This is the reference implementation of the transformer path described in the
paper: the paper's headline floor estimates are produced by fine-tuning GPT-2
per class with :class:`TransformerLanguageModel` under the seeded, committed
configurations in ``configs/``, so the transformer-based estimates can be
regenerated from this repository on their own.

The class conforms to the same duck-typed interface as
:class:`textbayes.language_models.NGramLanguageModel`:

* ``fit(texts)``            -> causal-LM fine-tune on the class-restricted texts.
* ``log_probability(text)`` -> ``(total_log_prob, n_scored_tokens)``.
* ``perplexity(texts)``     -> ``(perplexity, total_tokens, total_docs)``.

Truncation policy
-----------------
Each document is BPE-tokenized *without* special tokens and truncated to the
first ``max_length`` tokens (a right truncation, keeping the document start).
A single beginning-of-sequence token (GPT-2's ``<|endoftext|>``) is prepended so
that the first real token is scored conditioned on the model's document-start
state, matching how GPT-2 was pretrained. The model therefore conditions on the
full within-document history up to ``max_length`` tokens; anything past
``max_length`` is dropped and does not contribute to the log-probability or the
token count. The fraction of documents that hit the truncation limit is recorded
in :attr:`cost_info` so the truncation loss is auditable.
"""
from __future__ import annotations

import math
import random
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np


def set_all_seeds(seed: int) -> None:
    """Seed python, numpy and torch (CPU + CUDA) for reproducible fine-tuning."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TransformerLanguageModel:
    """GPT-2 (or any causal-LM checkpoint) wrapped for the Bayes-error pipeline.

    Parameters mirror the reference configuration recorded in the committed
    ``configs/*_gpt2.yaml`` files. Nothing is swept here: one fixed, defensible
    configuration is fine-tuned per class.
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        max_length: int = 128,
        epochs: int = 1,
        batch_size: int = 16,
        grad_accum: int = 1,
        learning_rate: float = 5e-5,
        weight_decay: float = 0.0,
        warmup_ratio: float = 0.0,
        precision: str = "bf16",
        seed: int = 7,
        eval_batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be at least 1")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if batch_size < 1 or grad_accum < 1:
            raise ValueError("batch_size and grad_accum must be at least 1")
        self.model_name = model_name
        self.max_length = int(max_length)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.precision = precision
        self.seed = int(seed)
        self.eval_batch_size = int(eval_batch_size)
        self._device_arg = device

        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None
        self._amp_dtype: Any = None
        # Populated by fit(); read by the experiment runner for the cost table.
        self.cost_info: dict[str, Any] = {}

    # -- setup ---------------------------------------------------------------
    def _resolve_device(self) -> Any:
        import torch

        if self._device_arg is not None:
            return torch.device(self._device_arg)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _resolve_amp_dtype(self, device: Any) -> Any:
        import torch

        if device.type != "cuda" or self.precision in (None, "fp32", "none"):
            return None
        if self.precision == "bf16":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        if self.precision == "fp16":
            return torch.float16
        return None

    def _ensure_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_name)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            self._tokenizer = tok
        return self._tokenizer

    def _bos_id(self) -> int:
        tok = self._ensure_tokenizer()
        bos = tok.bos_token_id
        if bos is None:
            bos = tok.eos_token_id
        return int(bos)

    # -- encoding ------------------------------------------------------------
    def _encode(self, text: str) -> tuple[list[int], bool]:
        """Return (bos + truncated token ids, truncated?) for one document."""
        tok = self._ensure_tokenizer()
        ids = tok.encode(str(text), add_special_tokens=False)
        truncated = len(ids) > self.max_length
        ids = ids[: self.max_length]
        return [self._bos_id()] + ids, truncated

    # -- fit -----------------------------------------------------------------
    def fit(self, texts: Iterable[str]) -> "TransformerLanguageModel":
        import torch
        from torch.optim import AdamW
        from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup

        set_all_seeds(self.seed)
        device = self._resolve_device()
        self._device = device
        self._amp_dtype = self._resolve_amp_dtype(device)
        tok = self._ensure_tokenizer()

        texts = [str(t) for t in texts]
        n_docs = len(texts)
        n_truncated = 0
        sequences: list[list[int]] = []
        for text in texts:
            ids, truncated = self._encode(text)
            n_truncated += int(truncated)
            sequences.append(ids)

        model = AutoModelForCausalLM.from_pretrained(self.model_name)
        model.resize_token_embeddings(len(tok))
        model.to(device)
        model.train()

        optimizer = AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        n_batches = max(1, math.ceil(len(sequences) / self.batch_size))
        optim_steps_per_epoch = max(1, math.ceil(n_batches / self.grad_accum))
        total_optim_steps = optim_steps_per_epoch * self.epochs
        warmup_steps = int(round(self.warmup_ratio * total_optim_steps))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        rng = np.random.default_rng(self.seed)
        pad_id = int(tok.pad_token_id)

        start = time.perf_counter()
        global_step = 0
        for _epoch in range(self.epochs):
            order = rng.permutation(len(sequences))
            optimizer.zero_grad(set_to_none=True)
            for batch_i in range(n_batches):
                batch_idx = order[batch_i * self.batch_size : (batch_i + 1) * self.batch_size]
                batch = [sequences[int(j)] for j in batch_idx]
                input_ids, attention_mask, labels = self._collate(batch, pad_id, device)
                with self._autocast():
                    out = model(
                        input_ids=input_ids, attention_mask=attention_mask, labels=labels
                    )
                    loss = out.loss / self.grad_accum
                loss.backward()
                if (batch_i + 1) % self.grad_accum == 0 or (batch_i + 1) == n_batches:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fit_seconds = time.perf_counter() - start

        model.eval()
        self._model = model

        self.cost_info = {
            "fit_seconds": float(fit_seconds),
            "n_train_docs": int(n_docs),
            "n_train_batches": int(n_batches),
            "optim_steps": int(global_step),
            "train_truncated_docs": int(n_truncated),
            "train_truncation_fraction": float(n_truncated / n_docs) if n_docs else 0.0,
            "device": str(device),
            "amp_dtype": str(self._amp_dtype) if self._amp_dtype is not None else "fp32",
        }
        if device.type == "cuda":
            self.cost_info["peak_vram_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated(device)
            )
            self.cost_info["peak_vram_reserved_bytes"] = int(
                torch.cuda.max_memory_reserved(device)
            )
        return self

    def _autocast(self) -> Any:
        import torch

        if self._amp_dtype is not None and self._device is not None and self._device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self._amp_dtype)
        return _nullcontext()

    def _collate(self, batch: list[list[int]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
        import torch

        max_len = max(len(seq) for seq in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, seq in enumerate(batch):
            n = len(seq)
            t = torch.tensor(seq, dtype=torch.long)
            input_ids[i, :n] = t
            attention_mask[i, :n] = 1
            labels[i, :n] = t  # HF shifts internally; pad stays -100
        return input_ids.to(device), attention_mask.to(device), labels.to(device)

    # -- scoring -------------------------------------------------------------
    def _require_model(self) -> Any:
        if self._model is None:
            raise RuntimeError("TransformerLanguageModel.fit must be called before scoring")
        return self._model

    def log_probability(self, text: str) -> tuple[float, int]:
        """Total log-probability of one document and its scored-token count.

        The score is ``sum_i log p(tok_i | tok_<i, bos)`` over the (up to
        ``max_length``) real tokens of the document. The prepended BOS token is
        conditioning context only and is never itself scored, so the returned
        token count equals the number of real tokens kept after truncation.
        """
        results = self.log_probabilities([text])
        return results[0]

    def log_probabilities(self, texts: Iterable[str]) -> list[tuple[float, int]]:
        """Batched :meth:`log_probability` for a list of documents."""
        import torch

        model = self._require_model()
        tok = self._ensure_tokenizer()
        pad_id = int(tok.pad_token_id)
        device = self._device

        encoded = [self._encode(str(t))[0] for t in texts]
        out: list[tuple[float, int]] = [(0.0, 0)] * len(encoded)
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        with torch.no_grad():
            for start in range(0, len(order), self.eval_batch_size):
                idx = order[start : start + self.eval_batch_size]
                batch = [encoded[i] for i in idx]
                input_ids, attention_mask, _ = self._collate(batch, pad_id, device)
                with self._autocast():
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                logits = logits.float()
                log_probs = torch.log_softmax(logits, dim=-1)
                # Predict position t+1 from position t: align targets to logits[:, :-1].
                targets = input_ids[:, 1:]
                gathered = log_probs[:, :-1, :].gather(2, targets.unsqueeze(-1)).squeeze(-1)
                target_mask = attention_mask[:, 1:].to(gathered.dtype)
                seq_logprob = (gathered * target_mask).sum(dim=1)
                seq_tokens = target_mask.sum(dim=1)
                for pos, i in enumerate(idx):
                    out[i] = (float(seq_logprob[pos].item()), int(seq_tokens[pos].item()))
        return out

    def perplexity(self, texts: Iterable[str]) -> tuple[float, int, int]:
        texts = [str(t) for t in texts]
        total_log_prob = 0.0
        total_tokens = 0
        total_docs = 0
        n_truncated = 0
        for _text in texts:
            total_docs += 1
        for (log_prob, token_count), text in zip(self.log_probabilities(texts), texts):
            total_log_prob += log_prob
            total_tokens += token_count
            _ids, truncated = self._encode(text)
            n_truncated += int(truncated)
        self.cost_info["eval_truncated_docs"] = int(n_truncated)
        self.cost_info["eval_truncation_fraction"] = (
            float(n_truncated / total_docs) if total_docs else 0.0
        )
        if total_tokens == 0:
            return float("inf"), total_tokens, total_docs
        return math.exp(-total_log_prob / total_tokens), total_tokens, total_docs

    # -- persistence (for crash-recoverable runs) ----------------------------
    def save(self, directory: str | Path) -> None:
        model = self._require_model()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(directory)
        self._ensure_tokenizer().save_pretrained(directory)

    @classmethod
    def load(cls, directory: str | Path, **kwargs: Any) -> "TransformerLanguageModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        directory = Path(directory)
        obj = cls(model_name=str(directory), **kwargs)
        tok = AutoTokenizer.from_pretrained(directory)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        obj._tokenizer = tok
        device = obj._resolve_device()
        obj._device = device
        obj._amp_dtype = obj._resolve_amp_dtype(device)
        model = AutoModelForCausalLM.from_pretrained(directory)
        model.to(device)
        model.eval()
        obj._model = model
        return obj


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None
