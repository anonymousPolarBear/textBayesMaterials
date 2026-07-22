import re
from collections.abc import Callable


def word_tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text.lower())


def whitespace_tokenize(text: str) -> list[str]:
    return text.split()


def char_tokenize(text: str) -> list[str]:
    return list(text)


TOKENIZERS: dict[str, Callable[[str], list[str]]] = {
    "word": word_tokenize,
    "space": whitespace_tokenize,
    "char": char_tokenize,
}


def get_tokenizer(name: str) -> Callable[[str], list[str]]:
    if name not in TOKENIZERS:
        known = ", ".join(sorted(TOKENIZERS))
        raise ValueError(f"Unknown tokenizer {name!r}. Expected one of: {known}")
    return TOKENIZERS[name]
