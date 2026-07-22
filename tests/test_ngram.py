from textbayes.language_models import NGramLanguageModel


def test_ngram_perplexity_is_finite() -> None:
    model = NGramLanguageModel(order=2, tokenizer="word", alpha=0.5)
    model.fit(["hello world", "hello there"])
    perplexity, tokens, docs = model.perplexity(["hello world"])
    assert perplexity > 0
    assert tokens > 0
    assert docs == 1
