"""Cross-encoder fine-tuning in plain PyTorch: listwise loss over [positive + hard negatives] per question."""
from __future__ import annotations

import copy
import random
import time


def make_groups(examples: list[dict], k_neg: int, rng: random.Random) -> list[tuple[str, list[str]]]:
    """(query, [positive, negative_1..negative_k]); short negative lists are filled by resampling."""
    groups = []
    for ex in examples:
        pool = [n["text"] for n in ex["negatives"]]
        if not pool:
            continue
        negs = rng.sample(pool, min(k_neg, len(pool)))
        negs += [rng.choice(pool) for _ in range(k_neg - len(negs))]
        groups.append((ex["query"], [ex["positive"]["text"], *negs]))
    return groups


def group_logits(model, tokenizer, groups, max_length: int):
    queries = [q for q, passages in groups for _ in passages]
    passages = [p for _, ps in groups for p in ps]
    batch = tokenizer(queries, passages, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    return model(**batch).logits.reshape(len(groups), -1)  # column 0 = the positive


def val_mrr(model, tokenizer, groups, max_length: int, batch_groups: int = 8) -> float:
    import torch

    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(groups), batch_groups):
            logits = group_logits(model, tokenizer, groups[i:i + batch_groups], max_length)
            ranks = (logits[:, 1:] >= logits[:, :1]).sum(dim=1) + 1  # a tie is not a win
            total += float((1.0 / ranks).sum())
    return total / max(len(groups), 1)


def train_reranker(model, tokenizer, train_groups, val_groups, *, epochs=3, lr=2e-5, batch_groups=4,
                   max_length=256, seed=13, log=print) -> list[dict]:
    """Keeps the weights of the best validation epoch (epoch 0 = the untouched model). Returns the per-epoch log."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = max(1, epochs * ((len(train_groups) + batch_groups - 1) // batch_groups))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, steps // 10), 1.0) * max(0.0, 1 - s / steps))
    history = [{"epoch": 0, "train_loss": None, "val_mrr": val_mrr(model, tokenizer, val_groups, max_length)}]
    best, best_state = history[0]["val_mrr"], copy.deepcopy(model.state_dict())
    log(f"epoch 0  val_mrr={best:.3f}")
    for epoch in range(1, epochs + 1):
        model.train()
        order, losses, t0 = list(train_groups), [], time.time()
        rng.shuffle(order)
        for i in range(0, len(order), batch_groups):
            logits = group_logits(model, tokenizer, order[i:i + batch_groups], max_length)
            loss = F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            losses.append(loss.item())
        mrr = val_mrr(model, tokenizer, val_groups, max_length)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "val_mrr": mrr})
        log(f"epoch {epoch}  train_loss={history[-1]['train_loss']:.4f}  val_mrr={mrr:.3f}  {time.time() - t0:.0f}s")
        if mrr > best:
            best, best_state = mrr, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history
