from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from .tokenization import get_tokenizer

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


@dataclass
class NGramLanguageModel:
    order: int = 3
    tokenizer: str = "word"
    alpha: float = 0.1
    vocabulary: set[str] = field(default_factory=set)
    context_counts: dict[tuple[str, ...], int] = field(default_factory=lambda: defaultdict(int))
    ngram_counts: dict[tuple[tuple[str, ...], str], int] = field(default_factory=lambda: defaultdict(int))

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError("order must be at least 1")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        self._tokenize = get_tokenizer(self.tokenizer)

    def fit(self, texts: Iterable[str]) -> "NGramLanguageModel":
        self.vocabulary.update({BOS, EOS, UNK})
        tokenized = [self._prepare(text, update_vocab=True) for text in texts]
        for tokens in tokenized:
            normalized = [token if token in self.vocabulary else UNK for token in tokens]
            for context, token in self._events(normalized):
                self.context_counts[context] += 1
                self.ngram_counts[(context, token)] += 1
        return self

    def log_probability(self, text: str) -> tuple[float, int]:
        tokens = self._prepare(text, update_vocab=False)
        log_prob = 0.0
        count = 0
        vocab_size = max(len(self.vocabulary), 1)
        for context, token in self._events(tokens):
            token = token if token in self.vocabulary else UNK
            numerator = self.ngram_counts.get((context, token), 0) + self.alpha
            denominator = self.context_counts.get(context, 0) + self.alpha * vocab_size
            log_prob += math.log(numerator / denominator)
            count += 1
        return log_prob, count

    def perplexity(self, texts: Iterable[str]) -> tuple[float, int, int]:
        total_log_prob = 0.0
        total_tokens = 0
        total_docs = 0
        for text in texts:
            log_prob, token_count = self.log_probability(text)
            total_log_prob += log_prob
            total_tokens += token_count
            total_docs += 1
        if total_tokens == 0:
            return float("inf"), total_tokens, total_docs
        return math.exp(-total_log_prob / total_tokens), total_tokens, total_docs

    def _prepare(self, text: str, update_vocab: bool) -> list[str]:
        tokens = self._tokenize(str(text))
        if update_vocab:
            self.vocabulary.update(tokens)
        normalized = [token if token in self.vocabulary else UNK for token in tokens]
        return [BOS] * max(self.order - 1, 0) + normalized + [EOS]

    def _events(self, tokens: list[str]):
        if self.order == 1:
            for token in tokens:
                yield tuple(), token
            return
        for idx in range(self.order - 1, len(tokens)):
            context = tuple(tokens[idx - self.order + 1 : idx])
            yield context, tokens[idx]
