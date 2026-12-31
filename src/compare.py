"""Compare two methods article by article on the articles both of them classified.

    python src/compare.py results/predictions/A.csv results/predictions/B.csv
"""
import argparse

import pandas as pd
from scipy.stats import binomtest


def compare(a, b):
    """Exact McNemar test: when only one method is right, is it a coin flip which?"""
    m = a.merge(b, on=["article_id", "actual"], suffixes=("_a", "_b"))
    only_a = int((m.is_correct_a & ~m.is_correct_b).sum())
    only_b = int((~m.is_correct_a & m.is_correct_b).sum())
    n = only_a + only_b
    return {"articles": len(m), "accuracy_a": m.is_correct_a.mean(),
            "accuracy_b": m.is_correct_b.mean(), "only_a_right": only_a,
            "only_b_right": only_b, "both_wrong": len(m) - n
            - int((m.is_correct_a & m.is_correct_b).sum()),
            "p_value": binomtest(only_a, n).pvalue if n else 1.0}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    x = p.parse_args()
    for k, v in compare(pd.read_csv(x.a), pd.read_csv(x.b)).items():
        print(k, round(v, 4))
