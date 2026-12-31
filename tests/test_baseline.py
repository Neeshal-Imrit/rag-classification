import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import check, make_splits
from evaluate import score
from results import save_run


def test_score_counts_the_pair_and_unparsed():
    r = score([2, 2, 3, 3, 0, 1], [2, 3, 2, 3, -1, 1])
    assert r["accuracy"] == 0.5
    assert (r["business_as_scitech"], r["scitech_as_business"]) == (1, 1)
    assert r["pair_confusion_rate"] == 0.5
    assert r["pair_share_of_errors"] == pytest.approx(2 / 3)
    assert r["unparsed"] == 1


def test_splits_are_disjoint_balanced_and_repeatable():
    df = pd.DataFrame({"id": range(400), "text": "x", "label": [0, 1, 2, 3] * 100})
    fit, val = make_splits(df, 40)
    assert not set(fit.id) & set(val.id)
    assert val.label.value_counts().tolist() == [10] * 4
    assert make_splits(df, 40)[1].id.tolist() == val.id.tolist()


def test_check_rejects_wrong_size():
    df = pd.DataFrame({"text": ["a"], "label": [0]})
    with pytest.raises(AssertionError):
        check(df, df)


def test_save_run_is_tidy_and_replaces_same_run(tmp_path):
    df = pd.DataFrame({"id": ["a", "b"], "label": [2, 3], "pred": [3, -1]})
    for _ in range(2):
        save_run("rag", "org/m", "test", df, 2.0, cost_usd=0.01, out=tmp_path)
    runs = pd.read_csv(tmp_path / "runs.csv")
    assert len(runs) == 1 and runs.cost_usd_per_1000[0] == 5
    p = pd.read_csv(tmp_path / "predictions" / f"{runs.run_id[0]}.csv")
    assert p.predicted.tolist() == ["Sci/Tech", "Unparsed"]
    assert p.is_business_scitech_mixup.tolist() == [True, False]
