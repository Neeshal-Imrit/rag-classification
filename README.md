# RAG for news classification

Does retrieving similar labelled articles help an LLM separate Business from Sci/Tech news?
This compares DistilBERT, FAISS retrieval, an LLM alone and RAG on the AG News dataset.
So far the DistilBERT baseline has results. The retrieval code is written but not yet run, and the LLM and RAG parts come next.

    pip install -r requirements.txt
    python src/data.py                                  # download, check, split
    python src/train_distilbert.py --train-size 20000   # about 26 min on 4 CPU cores
    python src/embed.py --limit 300                     # trial, then without --limit
    python src/retrieval.py                             # FAISS top-5 vote
    python -m pytest -q

`embed.py` needs Azure settings, listed at the top of the file.

If the DistilBERT download is blocked, set `HF_HUB_DISABLE_XET=1`.

## Results on the 7,600 test articles

| Method | Accuracy | Macro-F1 | Business/Sci-Tech mix-ups |
| --- | --- | --- | --- |
| DistilBERT, 20,000 training articles, 1 epoch | 91.8% | 0.918 | 310 (49.6% of all errors) |

`results/runs.csv` and `results/predictions/` hold the full results for Power BI. Relate them on `run_id`.
Prediction times were measured on a 4-core CPU without a GPU.
