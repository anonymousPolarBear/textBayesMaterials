import pandas as pd

from textbayes.data import apply_label_noise


def _frame(n_per_class: int = 50, n_classes: int = 4) -> pd.DataFrame:
    rows = []
    for cls in range(n_classes):
        for i in range(n_per_class):
            rows.append({"text": f"doc {cls} {i}", "label": cls})
    return pd.DataFrame(rows)


def test_zero_rate_is_identity() -> None:
    train = _frame()
    out = apply_label_noise(train, rate=0.0, seed=7)
    assert out["label"].tolist() == train["label"].tolist()


def test_flips_expected_count_to_a_different_class() -> None:
    train = _frame(n_per_class=50, n_classes=4)  # 200 rows
    out = apply_label_noise(train, rate=0.1, seed=7)
    changed = (out["label"].to_numpy() != train["label"].to_numpy())
    assert changed.sum() == round(0.1 * len(train))  # exactly 20
    # every changed row must have moved to a genuinely different class
    assert (out.loc[changed, "label"].to_numpy() != train.loc[changed, "label"].to_numpy()).all()
    # class set is preserved (no labels invented outside the original classes)
    assert set(out["label"].unique()) <= set(train["label"].unique())


def test_is_reproducible_with_seed() -> None:
    train = _frame()
    a = apply_label_noise(train, rate=0.2, seed=7)
    b = apply_label_noise(train, rate=0.2, seed=7)
    c = apply_label_noise(train, rate=0.2, seed=8)
    assert a["label"].tolist() == b["label"].tolist()
    assert a["label"].tolist() != c["label"].tolist()


def test_does_not_mutate_input() -> None:
    train = _frame()
    original = train["label"].tolist()
    apply_label_noise(train, rate=0.3, seed=7)
    assert train["label"].tolist() == original
