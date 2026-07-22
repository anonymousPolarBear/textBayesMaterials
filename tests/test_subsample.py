import pandas as pd

from textbayes.data import subsample_train_per_class


def _frame(n_per_class: int = 100, n_classes: int = 4) -> pd.DataFrame:
    rows = []
    for cls in range(n_classes):
        for i in range(n_per_class):
            rows.append({"text": f"doc {cls} {i}", "label": cls})
    return pd.DataFrame(rows)


def test_full_fraction_is_identity() -> None:
    train = _frame()
    out = subsample_train_per_class(train, fraction=1.0, seed=7)
    assert out["label"].tolist() == train["label"].tolist()


def test_keeps_fraction_per_class() -> None:
    train = _frame(n_per_class=100, n_classes=4)  # 400 rows
    out = subsample_train_per_class(train, fraction=0.25, seed=7)
    counts = out["label"].value_counts().to_dict()
    # each class kept round(0.25 * 100) = 25 rows -> priors preserved
    assert set(counts.values()) == {25}
    assert len(out) == 100
    assert set(out["label"].unique()) == set(train["label"].unique())


def test_is_reproducible_with_seed() -> None:
    train = _frame()
    a = subsample_train_per_class(train, fraction=0.5, seed=7)
    b = subsample_train_per_class(train, fraction=0.5, seed=7)
    c = subsample_train_per_class(train, fraction=0.5, seed=8)
    assert a["text"].tolist() == b["text"].tolist()
    assert a["text"].tolist() != c["text"].tolist()


def test_keeps_at_least_one_per_class() -> None:
    train = _frame(n_per_class=3, n_classes=2)
    out = subsample_train_per_class(train, fraction=0.1, seed=7)
    # round(0.1 * 3) = 0 -> floored up to 1 so no class disappears
    assert set(out["label"].unique()) == {0, 1}
    assert (out["label"].value_counts() == 1).all()


def test_rejects_non_positive_fraction() -> None:
    train = _frame()
    for bad in (0.0, -0.1):
        try:
            subsample_train_per_class(train, fraction=bad, seed=7)
        except ValueError:
            continue
        raise AssertionError(f"fraction {bad} should have raised")


def test_does_not_mutate_input() -> None:
    train = _frame()
    original = train["text"].tolist()
    subsample_train_per_class(train, fraction=0.5, seed=7)
    assert train["text"].tolist() == original
