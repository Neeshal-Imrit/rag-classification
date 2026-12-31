"""Fine-tune DistilBERT and save test predictions."""
import argparse
import json
import time

import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from data import LABELS, SEED, load
from results import save_run


def batches(df, tok, size, max_len, shuffle=False):
    def collate(rows):
        enc = tok([r[0] for r in rows], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        return enc, torch.tensor([r[1] for r in rows])
    return DataLoader(list(zip(df.text, df.label)), batch_size=size,
                      shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return [i for enc, _ in loader
            for i in model(**enc.to(device)).logits.argmax(-1).tolist()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--train-size", type=int, default=0, help="0 = all 108,000")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    a = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fit, val, test = load("fit"), load("val"), load("test")
    if a.train_size:
        fit = fit.sample(a.train_size, random_state=SEED)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(LABELS)).to(device)
    loader = batches(fit, tok, a.batch_size, a.max_len, shuffle=True)
    steps = len(loader) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)

    start = time.time()
    step = 0
    for _ in range(a.epochs):
        model.train()
        for enc, y in loader:
            loss = model(**enc.to(device), labels=y.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"{step}/{steps} loss {loss.item():.3f} "
                      f"{time.time() - start:.0f}s", flush=True)
    train_seconds = time.time() - start

    print(f"trained in {train_seconds:.0f}s", flush=True)
    for name, df in (("val", val), ("test", test)):
        start = time.time()
        df = df.assign(pred=predict(model, batches(df, tok, 128, a.max_len), device))
        row = save_run("distilbert", a.model, name, df, time.time() - start,
                       train_size=len(fit))
        print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    main()
