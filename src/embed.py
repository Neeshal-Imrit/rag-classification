"""Embed the fit and test articles with Azure OpenAI. Safe to stop and rerun.

Needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_EMBEDDING_DEPLOYMENT (the deployment name)
and either AZURE_OPENAI_API_KEY or an `az login` with the Cognitive Services
OpenAI User role.
"""
import argparse
import os

import numpy as np

from data import DATA, load

DIMS = 512  # text-embedding-3 models can return shorter vectors: 120k x 512 = 0.25 GB
BATCH = 256


def client():
    from openai import OpenAI
    key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not key:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
        key = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
    base = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/"
    return OpenAI(base_url=base, api_key=key, max_retries=8)


def embed_all(texts, call, cache):
    """Embed in batches, saving each one so that a rerun continues where it stopped."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for start in range(0, len(texts), BATCH):
        path = cache / f"{start:07d}.npy"
        if not path.exists():
            vectors = np.asarray(call(texts[start:start + BATCH]), dtype="float32")
            np.save(path, vectors)
            print(f"{start + len(vectors)}/{len(texts)}", flush=True)
        parts.append(np.load(path))
    return np.concatenate(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="first N per split, for a trial")
    limit = p.parse_args().limit
    deployment, api = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"], client()
    tokens = 0

    def call(batch):
        nonlocal tokens
        r = api.embeddings.create(model=deployment, input=batch, dimensions=DIMS)
        tokens += r.usage.total_tokens
        return [d.embedding for d in r.data]

    for split in ("fit", "test"):
        texts = load(split).text.tolist()
        name = f"{split}_{limit}" if limit else split
        vectors = embed_all(texts[:limit or None], call, DATA / "cache" / f"{deployment}_{name}")
        np.save(DATA / f"emb_{name}.npy", vectors)
        print(name, vectors.shape, "tokens used this run:", tokens)


if __name__ == "__main__":
    main()
