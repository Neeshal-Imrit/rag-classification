"""Index the fit articles in FAISS and classify test articles by a vote of the 5 nearest."""
import argparse
import time

import faiss
import numpy as np

from data import DATA, load
from results import save_run

K = 5


def build_index(vectors):
    """Exact search: inner product on unit vectors is cosine similarity."""
    vectors = np.array(vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search(index, queries, k=K):
    queries = np.array(queries, dtype="float32")
    faiss.normalize_L2(queries)
    return index.search(queries, k)


def vote(scores, labels, classes=4):
    """Most votes wins; a tie goes to the class with the higher total similarity."""
    out = []
    for s, l in zip(scores, labels):
        count = np.bincount(l, minlength=classes)
        total = np.bincount(l, weights=s, minlength=classes)
        out.append(max(range(classes), key=lambda c: (count[c], total[c])))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query-tokens", type=int, default=0,
                   help="tokens embed.py used for the test split")
    p.add_argument("--price", type=float, default=0.02, help="USD per 1M embedding tokens")
    a = p.parse_args()
    fit, test = load("fit"), load("test")
    index = build_index(np.load(DATA / "emb_fit.npy"))
    faiss.write_index(index, str(DATA / "fit.faiss"))
    # Search time only: embedding the query is a separate Azure call, not timed here.
    start = time.time()
    scores, ids = search(index, np.load(DATA / "emb_test.npy"))
    np.save(DATA / "test_neighbours.npy", ids)  # reused by the RAG prompt in step 2
    test["pred"] = vote(scores, fit.label.to_numpy()[ids])
    print(save_run("retrieval_only", f"faiss-top{K}", "test", test,
                   time.time() - start, a.query_tokens * a.price / 1e6,
                   train_size=len(fit)))


if __name__ == "__main__":
    main()
