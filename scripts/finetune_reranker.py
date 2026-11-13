"""Fine-tunes the cross-encoder on data/rerank (CPU). Run `--smoke` first (2 minutes): it trains a few steps, saves,
reloads through sentence-transformers and scores two pairs.
Usage: $env:PYTHONPATH="src"; uv run python scripts/finetune_reranker.py --smoke
       uv run python scripts/finetune_reranker.py --out models/reranker-ft"""
import argparse
import json
import random
import tempfile
import time
from pathlib import Path

from MantiClone.retrieval.finetune import make_groups, train_reranker
from MantiClone.retrieval.rerank import RERANK_MODEL


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=RERANK_MODEL)
    ap.add_argument("--train", default="data/rerank/train.jsonl")
    ap.add_argument("--val", default="data/rerank/val.jsonl")
    ap.add_argument("--out", default="models/reranker-ft")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--negatives", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4, help="questions per step (x (1+negatives) pairs)")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import os

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(os.cpu_count() or 4)
    rng = random.Random(args.seed)
    train, val = make_groups(load(args.train), args.negatives, rng), make_groups(load(args.val), args.negatives, rng)
    if args.smoke:
        train, val, args.epochs = train[:8], val[:4], 1
        args.out = tempfile.mkdtemp(prefix="reranker-smoke-")
    print(f"{len(train)} train questions, {len(val)} validation questions, base {args.base}")
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1)
    t0 = time.time()
    history = train_reranker(model, tok, train, val, epochs=args.epochs, lr=args.lr, batch_groups=args.batch,
                             max_length=args.max_length, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "training_log.json").write_text(json.dumps(
        {"args": vars(args), "n_train": len(train), "n_val": len(val), "seconds": round(time.time() - t0),
         "history": history}, indent=1), encoding="utf-8")
    print(f"saved {out}")
    if args.smoke:
        from MantiClone.retrieval.rerank import default_reranker

        score = default_reranker(str(out))
        print("reload ok, scores:", score("Que signifie HBA ?", ["HBA | Carte de connexion FC", "Annexe index"]))


if __name__ == "__main__":
    main()
