"""Index the fit articles in FAISS and classify test articles by a vote of the 5 nearest."""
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
    fit, test = load("fit"), load("test")
    index = build_index(np.load(DATA / "emb_fit.npy"))
    faiss.write_index(index, str(DATA / "fit.faiss"))
    start = time.time()
    scores, ids = search(index, np.load(DATA / "emb_test.npy"))
    np.save(DATA / "test_neighbours.npy", ids)  # reused by the RAG prompt in step 2
    test["pred"] = vote(scores, fit.label.to_numpy()[ids])
    print(save_run("retrieval_only", f"faiss-top{K}", "test", test,
                   time.time() - start, train_size=len(fit)))


if __name__ == "__main__":
    main()
