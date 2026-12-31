"""Save every run as two tidy tables that Power BI can load and relate on run_id.

results/runs.csv                  one row per method and split (metrics, time, cost)
results/predictions/<run_id>.csv  one row per article (actual, predicted)
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data import LABELS
from evaluate import score

OUT = Path(__file__).resolve().parents[1] / "results"
NAMES = dict(enumerate(LABELS)) | {-1: "Unparsed"}


def save_run(method, model, split, df, seconds, cost_usd=0.0, train_size=None, out=OUT):
    """df needs id, label, pred. `seconds` is prediction time, not training time.
    Saving the same method, model and split again replaces the earlier run."""
    run_id = f"{method}_{model}_{split}".replace("/", "-")
    metrics = score(df.label, df.pred)
    metrics.pop("confusion")  # Power BI builds the matrix from the predictions
    row = {"run_id": run_id, "method": method, "model": model, "split": split,
           "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "train_size": train_size, "predict_seconds": seconds,
           "seconds_per_1000": seconds / len(df) * 1000,
           "cost_usd": cost_usd, "cost_usd_per_1000": cost_usd / len(df) * 1000,
           **metrics}

    (out / "predictions").mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame({"run_id": run_id, "article_id": df.id.values,
                         "actual": df.label.map(NAMES).values,
                         "predicted": df.pred.map(NAMES).values})
    pred["is_correct"] = pred.actual == pred.predicted
    pair = {"Business", "Sci/Tech"}
    pred["is_business_scitech_mixup"] = (
        ~pred.is_correct & pred.actual.isin(pair) & pred.predicted.isin(pair))
    pred.to_csv(out / "predictions" / f"{run_id}.csv", index=False)

    path = out / "runs.csv"
    runs = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        runs = pd.concat([old[old.run_id != run_id], runs], ignore_index=True)
    runs.to_csv(path, index=False)
    return row
