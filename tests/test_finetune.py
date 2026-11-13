"""Fine-tuning loop on a tiny random BERT and a toy tokenizer (needs torch; no download)."""
import random
import zlib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from MantiClone.retrieval.finetune import group_logits, make_groups, train_reranker, val_mrr  # noqa: E402


class ToyTokenizer:
    def __call__(self, queries, passages, truncation=True, max_length=32, padding=True, return_tensors="pt"):
        ids = [[zlib.crc32(w.encode()) % 500 + 1 for w in (q + " " + p).split()][:max_length]
               for q, p in zip(queries, passages)]
        width = max(map(len, ids))
        input_ids = torch.tensor([i + [0] * (width - len(i)) for i in ids])
        return {"input_ids": input_ids, "attention_mask": (input_ids > 0).long(), "token_type_ids": torch.zeros_like(input_ids)}


def tiny_model():
    cfg = transformers.BertConfig(vocab_size=600, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                  intermediate_size=64, num_labels=1)
    return transformers.BertForSequenceClassification(cfg)


def examples(n):
    return [{"query": f"mot{i}", "positive": {"text": f"mot{i} reponse{i}"},
             "negatives": [{"text": f"autre{j} bruit{j}"} for j in range(4)]} for i in range(n)]


def test_make_groups_shapes_and_filling():
    groups = make_groups(examples(3) + [{"query": "q", "positive": {"text": "p"}, "negatives": []}], 3, random.Random(0))
    assert len(groups) == 3 and all(len(ps) == 4 and ps[0].startswith("mot") for _, ps in groups)
    short = make_groups([{"query": "q", "positive": {"text": "p"}, "negatives": [{"text": "n"}]}], 3, random.Random(0))
    assert short[0][1] == ["p", "n", "n", "n"]


def test_group_logits_put_the_positive_in_column_zero_shape():
    groups = make_groups(examples(2), 3, random.Random(0))
    assert group_logits(tiny_model(), ToyTokenizer(), groups, 32).shape == (2, 4)


def test_training_reduces_loss_and_keeps_the_best_epoch():
    groups = make_groups(examples(8), 3, random.Random(0))
    model, tok = tiny_model(), ToyTokenizer()
    history = train_reranker(model, tok, groups, groups, epochs=25, lr=5e-3, batch_groups=4, max_length=32,
                             seed=1, log=lambda *_: None)
    assert history[0]["epoch"] == 0 and history[0]["train_loss"] is None
    assert history[-1]["train_loss"] < history[1]["train_loss"] * 0.8
    best = max(h["val_mrr"] for h in history)
    assert abs(val_mrr(model, tok, groups, 32) - best) < 1e-6  # the saved weights are the best epoch's
