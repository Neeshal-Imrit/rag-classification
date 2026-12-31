import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare import compare


def frame(ids, correct):
    return pd.DataFrame({"article_id": ids, "actual": "World", "is_correct": correct})


def test_compare_uses_shared_articles_only():
    a = frame(list("abcdef"), [True] * 5 + [False])
    b = frame(list("abcdez"), [False] * 5 + [True])
    r = compare(a, b)
    assert (r["articles"], r["only_a_right"], r["only_b_right"]) == (5, 5, 0)
    assert r["p_value"] == 0.0625
