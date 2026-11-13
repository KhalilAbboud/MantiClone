"""Training data for the reranker, generated from the corpus itself (pure functions; DB access lives in the script).
Honest limits: one small manual, template questions, no human verification of each pair. Elements used by any
evaluation set never become training positives, and the split is by ELEMENT, not by question."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .search import normalize


def _cells(text: str) -> list[str]:
    return [c.strip() for c in text.split(" | ")]


def generate_queries(element_id: str, modality: str, text: str, meta: dict | None, max_queries: int = 4) -> list[dict]:
    """Template questions about one element. `probe` is a string that makes another passage a likely
    FALSE negative for the question (it mentions the same code or value), so such passages are not used as negatives."""
    meta, groups = meta or {}, {}
    if modality == "table_row":
        cells, header = _cells(text), meta.get("header") or []
        if len(cells) >= 2 and cells[0]:
            key = cells[0]
            groups["term"] = [{"template": "term", "query": f"Que signifie {key} ?", "probe": key}]
            groups["reverse"] = [{"template": "reverse", "query": f"À quoi correspond « {v} » ?", "probe": v}
                                 for v in cells[1:] if len(v) >= 12]
            groups["column"] = [{"template": "column", "query": f"Quelle est la valeur de « {header[j]} » pour {key} ?",
                                 "probe": key} for j in range(1, min(len(cells), len(header)))]
    elif modality == "figure":
        caption = text.split(":", 1)[1].strip() if ":" in text else text.strip()
        groups["figure"] = [{"template": "figure", "query": f"Que montre {element_id} ?", "probe": element_id}]
        if len(caption) >= 30:
            groups["figure_caption"] = [{"template": "figure_caption", "probe": caption[:80],
                                         "query": f"Quel schéma correspond à : {caption[:80]} ?"}]
    elif text.strip():
        first = text.strip().splitlines()[0].strip()
        if 8 <= len(first) <= 120:
            groups["section"] = [{"template": "section", "query": f"Que dit le manuel sur « {first} » ?", "probe": first}]
    out = []  # round-robin over templates so a 4-column row yields varied questions, not four of one kind
    while any(groups.values()) and len(out) < max_queries:
        for g in groups.values():
            if g and len(out) < max_queries:
                out.append(g.pop(0))
    return out


def split_of(document_id: str, element_id: str) -> str:
    """Stable split by element: 20% test, 10% val, 70% train."""
    h = int(hashlib.sha256(f"{document_id}/{element_id}".encode()).hexdigest()[:8], 16) % 10
    return "test" if h < 2 else "val" if h == 2 else "train"


def load_excluded(eval_dir: Path) -> set[str]:
    """Every element an evaluation set points at: never a training positive."""
    ids: set[str] = set()
    for name in ("qa_set", "answer_set", "heldout_set", "heldout2_set"):
        path = eval_dir / f"{name}.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    ids |= set(item.get("gold", [])) | set(item.get("cite_any", []))
    return ids


def build_examples(elements: list[dict], candidates_fn, texts: dict[str, str], excluded: set[str],
                   k_neg: int = 3, min_neg: int = 2) -> list[dict]:
    """elements: dicts with element_id, document_id, modality, text, meta, links. candidates_fn(query) -> ranked ids."""
    out = []
    for e in elements:
        eid = e["element_id"]
        if eid in excluded or eid not in texts:
            continue
        for q in generate_queries(eid, e["modality"], e["text"], e.get("meta")):
            probe = normalize(q["probe"])
            negs = [c for c in candidates_fn(q["query"])
                    if c != eid and c in texts and c not in (e.get("links") or []) and probe not in normalize(texts[c])]
            if len(negs) < min_neg:
                continue
            out.append({"query": q["query"], "template": q["template"], "element_id": eid,
                        "split": split_of(e["document_id"], eid), "positive": {"id": eid, "text": texts[eid]},
                        "negatives": [{"id": c, "text": texts[c]} for c in negs[:k_neg + 3]]})
    return out
