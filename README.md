# RAG for news classification

Does retrieving similar labelled articles help an LLM separate Business from Sci/Tech news?
This compares DistilBERT, FAISS retrieval, an LLM alone and RAG on the AG News dataset.
**Answer:** yes, by a lot. RAG lifts gpt-4.1-mini from 83.1% to 91.7% accuracy. But a plain vote among the
same retrieved articles does slightly better (92.3%), far more cheaply.

    pip install -r requirements.txt
    python src/data.py                                  # download, check, split
    python src/train_distilbert.py --train-size 20000   # about 26 min on 4 CPU cores
    python src/embed.py --limit 300                     # trial, then without --limit (about 45 min)
    python src/retrieval.py                             # FAISS top-5 vote
    python src/llm.py --mode alone --limit 300          # LLM without context
    python src/llm.py --mode rag --limit 300            # LLM with the 5 nearest articles
    python -m pytest -q

Set these for the Azure steps:

    AZURE_OPENAI_ENDPOINT              https://<resource>.services.ai.azure.com
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT  text-embedding-3-small
    AZURE_OPENAI_CHAT_DEPLOYMENT       gpt-4.1-mini
    AZURE_OPENAI_API_KEY               leave unset to sign in with `az login` instead

If the DistilBERT download is blocked, set `HF_HUB_DISABLE_XET=1`.

## Results on the 7,600 test articles

| Method | Accuracy | Macro-F1 | Business/Sci-Tech mix-ups | Cost per 1,000 articles |
| --- | --- | --- | --- | --- |
| Retrieval only (FAISS, vote of 5) | 92.3% | 0.923 | 272 | $0.001 |
| DistilBERT, 1 epoch on 20,000 articles | 91.8% | 0.918 | 310 | no API cost |
| RAG (gpt-4.1-mini + 5 nearest articles) | 91.7% | 0.917 | 309 | $0.166 |
| gpt-4.1-mini alone | 83.1% | 0.825 | 829 | $0.039 |

- Retrieval searches 108,000 labelled articles, while DistilBERT trained on 20,000.
- Alone, the LLM labels 771 Sci/Tech articles as Business. With retrieved examples that falls to 210.
- RAG and retrieval only give the same answer on 96% of articles. Where only one of them is right, it is
  retrieval 172 times and RAG 124 times (exact McNemar test, p = 0.006).
- RAG and DistilBERT are level (p = 0.86).
- Azure's content filter blocked 11 articles for the LLM alone and 5 for RAG. They count as wrong.
- Costs use Azure Global Standard list prices on 2026-12-31. RAG's cost leaves out embedding the query,
  which adds about $0.001 per 1,000 articles.

`python src/compare.py A.csv B.csv` compares any two prediction files this way.

`results/runs.csv` and `results/predictions/` hold the full results for Power BI. Relate them on `run_id`.
Prediction times were measured on a 4-core CPU without a GPU.
