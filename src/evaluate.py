"""Score a predictions CSV (columns: id, label, pred). Shared by every method."""
import argparse
import json

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data import LABELS

BUSINESS, SCITECH = LABELS.index("Business"), LABELS.index("Sci/Tech")


def score(label, pred) -> dict:
    """An unparseable LLM answer should be stored as pred = -1; it counts as wrong."""
    ids = list(range(len(LABELS)))
    cm = confusion_matrix(label, pred, labels=[*ids, -1])
    b2s, s2b = int(cm[BUSINESS, SCITECH]), int(cm[SCITECH, BUSINESS])
    errors = int(cm.sum() - cm.trace())
    support = int(cm[BUSINESS].sum() + cm[SCITECH].sum())
    return {
        "n": int(cm.sum()),
        "accuracy": accuracy_score(label, pred),
        "macro_f1": f1_score(label, pred, labels=ids, average="macro", zero_division=0),
        "business_as_scitech": b2s,
        "scitech_as_business": s2b,
        # Share of Business and Sci/Tech articles mistaken for the other class.
        "pair_confusion_rate": (b2s + s2b) / support if support else 0.0,
        # Share of all errors that this one pair explains.
        "pair_share_of_errors": (b2s + s2b) / errors if errors else 0.0,
        "unparsed": int(cm[:, -1].sum()),
        "confusion": cm[:4].tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions")
    df = pd.read_csv(p.parse_args().predictions)
    print(json.dumps(score(df.label, df.pred), indent=2))
