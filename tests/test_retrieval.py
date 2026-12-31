import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embed import embed_all
from retrieval import build_index, search, vote


def test_search_finds_same_direction_whatever_the_length():
    index = build_index([[10, 0], [0, 1], [-1, 0]])
    _, ids = search(index, [[0.1, 0.01]], k=2)
    assert ids[0].tolist() == [0, 1]


def test_vote_majority_then_similarity_breaks_ties():
    s = np.array([[.9, .5, .5, .5, .1], [.9, .8, .3, .2, .1]])
    l = np.array([[2, 3, 3, 3, 0], [2, 3, 2, 3, 0]])
    assert vote(s, l) == [3, 2]


def test_embedding_resumes_without_paying_twice(tmp_path):
    calls = []
    def call(batch):
        calls.append(len(batch))
        return [[float(t)] for t in batch]
    texts = [str(i) for i in range(300)]
    first = embed_all(texts, call, tmp_path)
    again = embed_all(texts, call, tmp_path)
    assert calls == [256, 44]
    assert first[:, 0].tolist() == again[:, 0].tolist() == list(map(float, range(300)))
