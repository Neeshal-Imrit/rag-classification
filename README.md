# RAG for news classification

Does retrieving similar labelled articles help an LLM separate Business from Sci/Tech news?
This compares DistilBERT, FAISS retrieval, an LLM alone and RAG on the AG News dataset.
DistilBERT and retrieval have full results. The LLM alone and RAG have been tried on 300 articles.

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

## Results

Full test set (7,600 articles):

| Method | Labelled articles used | Accuracy | Macro-F1 | Business/Sci-Tech mix-ups |
| --- | --- | --- | --- | --- |
| DistilBERT, 1 epoch | 20,000 | 91.8% | 0.918 | 310 |
| Retrieval only (FAISS, vote of 5) | 108,000 | 92.3% | 0.923 | 272 |

Trial on the same 300 random test articles for every method:

| Method | Accuracy | Business/Sci-Tech mix-ups |
| --- | --- | --- |
| gpt-4.1-mini alone | 83.0% | 30 |
| DistilBERT | 91.0% | 11 |
| Retrieval only | 92.7% | 9 |
| RAG (gpt-4.1-mini + 5 nearest articles) | 93.7% | 9 |

With 300 articles, differences of a few points between the last three are within chance.
The gap between the LLM alone and the rest is not.

`results/runs.csv` and `results/predictions/` hold the full results for Power BI. Relate them on `run_id`.
Prediction times were measured on a 4-core CPU without a GPU.
