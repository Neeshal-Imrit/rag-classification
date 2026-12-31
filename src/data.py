"""Download AG News, check it, and write fixed train/validation/test splits."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 42
DATA = Path(__file__).resolve().parents[1] / "data"
BASE = "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data"
FILES = {
    "train": "train-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}


def check(train: pd.DataFrame, test: pd.DataFrame) -> None:
    assert len(train) == 120_000, len(train)
    assert len(test) == 7_600, len(test)
    for name, df in (("train", train), ("test", test)):
        assert set(df.label) == set(range(len(LABELS))), name
        assert df.text.str.strip().ne("").all(), f"empty text in {name}"
        assert df.label.value_counts().nunique() == 1, f"{name} is not balanced"


def make_splits(train: pd.DataFrame, val_size: int = 12_000):
    """Hold out validation from train. The official test set is never touched."""
    fit, val = train_test_split(
        train, test_size=val_size, stratify=train.label, random_state=SEED
    )
    return fit, val


def load(split: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{split}.parquet")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    raw = {}
    for name, filename in FILES.items():
        df = pd.read_parquet(f"{BASE}/{filename}")[["text", "label"]]
        df.insert(0, "id", [f"{name}-{i}" for i in range(len(df))])
        raw[name] = df
    check(raw["train"], raw["test"])
    # Articles in both sets would let retrieval copy the answer, so count them.
    overlap = raw["test"].text.isin(set(raw["train"].text)).sum()
    print(f"test articles that also appear word for word in train: {overlap}")
    fit, val = make_splits(raw["train"])
    for name, df in (("fit", fit), ("val", val), ("test", raw["test"])):
        df.to_parquet(DATA / f"{name}.parquet", index=False)
        print(name, len(df))


if __name__ == "__main__":
    main()
