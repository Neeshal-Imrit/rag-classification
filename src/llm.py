"""Classify test articles with an Azure OpenAI chat model, alone or with RAG.

    python src/llm.py --mode alone --limit 300
    python src/llm.py --mode rag   --limit 300

Uses the same Azure settings as embed.py plus AZURE_OPENAI_CHAT_DEPLOYMENT.
Every answer is saved as it arrives, so a stopped run continues where it left off.
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from data import DATA, LABELS, SEED, load
from embed import client
from results import save_run

SYSTEM = (
    "Classify the news article into exactly one category: World, Sports, Business "
    "or Sci/Tech. Reply with the category name only.")
RAG_NOTE = (
    " Similar articles with their correct categories come first. Use them as guidance, "
    "but judge the final article on its own content.")


def build_messages(text, examples=()):
    """examples: (text, label name) pairs, nearest first. Articles are data, so they
    go in the user message, away from the instructions."""
    if not examples:
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Article: {text}\nCategory:"}]
    shown = "\n\n".join(f"Article: {t}\nCategory: {l}" for t, l in examples)
    return [{"role": "system", "content": SYSTEM + RAG_NOTE},
            {"role": "user", "content": f"{shown}\n\nArticle: {text}\nCategory:"}]


def parse(answer):
    """Return the label id, or -1 if the answer is not exactly one category."""
    clean = (answer or "").strip().strip(".*\"'").lower()
    names = [l.lower() for l in LABELS]
    return names.index(clean) if clean in names else -1


class Pace:
    """Space out request starts to stay under a requests-per-minute limit."""
    def __init__(self, per_minute):
        self.gap, self.next, self.lock = 60 / per_minute, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        time.sleep(start - now)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["alone", "rag"], required=True)
    p.add_argument("--limit", type=int, default=0, help="random sample size, 0 = all")
    p.add_argument("--rpm", type=int, default=90)
    # gpt-4.1-mini, Azure Global Standard list prices on 2026-12-31
    p.add_argument("--price-in", type=float, default=0.40, help="USD per 1M input tokens")
    p.add_argument("--price-out", type=float, default=1.60, help="USD per 1M output tokens")
    a = p.parse_args()
    deployment = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"]
    from openai import BadRequestError

    fit, test = load("fit"), load("test")
    neighbours = np.load(DATA / "test_neighbours.npy") if a.mode == "rag" else None
    rows = test.sample(a.limit, random_state=SEED) if a.limit else test

    cache = DATA / "cache" / f"{deployment}_{a.mode}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        done = {r["id"]: r for r in map(json.loads, cache.read_text().splitlines())}

    api, pace, lock = client(), Pace(a.rpm), threading.Lock()

    def ask(i):
        examples = ()
        if neighbours is not None:
            near = fit.iloc[neighbours[i]]
            examples = [(t, LABELS[l]) for t, l in zip(near.text, near.label)]
        pace.wait()
        start = time.monotonic()
        try:
            r = api.chat.completions.create(
                model=deployment, temperature=0, max_tokens=8, seed=SEED,
                messages=build_messages(test.text.iloc[i], examples))
            row = {"answer": r.choices[0].message.content,
                   "in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
        except BadRequestError as e:
            if e.code != "content_filter":
                raise
            row = {"answer": None, "in": 0, "out": 0, "filtered": True}
        row |= {"id": test.id.iloc[i], "seconds": time.monotonic() - start}
        with lock, cache.open("a") as f:
            f.write(json.dumps(row) + "\n")
            done[row["id"]] = row
            if len(done) % 100 == 0:
                print(len(done), flush=True)

    todo = [i for i in rows.index if test.id.iloc[i] not in done]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(ask, todo))

    got = [done[i] for i in rows.id]
    rows = rows.assign(pred=[parse(r["answer"]) for r in got])
    tokens_in, tokens_out = sum(r["in"] for r in got), sum(r["out"] for r in got)
    cost = (tokens_in * a.price_in + tokens_out * a.price_out) / 1e6
    # Sum of response times, i.e. the time for one request after another.
    row = save_run("llm_alone" if a.mode == "alone" else "rag", deployment,
                   f"test{a.limit or ''}", rows, sum(r["seconds"] for r in got), cost)
    print(json.dumps(row, indent=2, default=str))
    print("tokens in/out:", tokens_in, tokens_out,
          "| blocked by content filter:", sum(r.get("filtered", False) for r in got))


if __name__ == "__main__":
    main()
