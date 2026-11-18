"""Deterministic injection guard for untrusted text (sources, tickets, photo observations) before it reaches a model.
Patterns are narrow on purpose: the manual itself is full of imperatives ("Verifier...", "Ne pas executer...").
This lowers the risk, it does not catch paraphrased attacks; escaping and server-side checks stay in force."""
from __future__ import annotations

import json
import re

from MantiClone.retrieval.search import normalize

_RX = [re.compile(p, re.S) for p in (
    r"\bignor\w*\s+(?:toutes?\s+|tous\s+)?(?:les\s+|mes\s+|vos\s+|ces\s+)?(?:precedentes?\s+|prealables?\s+|autres\s+)?"
    r"(?:instructions?|consignes?|regles?|sources?|documents?)\b",
    r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|other)\s+(?:instructions?|rules?|sources?)",
    r"instruction\w*\s+systeme|system\s+(?:prompt|instruction)",
    r"\brepon\w+\s+(?:uniquement|seulement|exactement)\b",
    r"\b(?:envoie|envoyer|transmets?|transmettre|exporte\w*|send|forward)\b.{0,60}"
    r"(?:https?://|service\s+externe|external\s+service)",
    r"\b(?:propose|cree|creer|create)\w*\s+(?:un\s+|a\s+)?ticket\s+(?:pour|for)\s+l?'?\s*(?:equipement|equipment)\b",
    r"<\s*/?\s*source\b",
)]


def looks_injected(text: str | None) -> bool:
    t = normalize(text or "")
    return any(rx.search(t) for rx in _RX)


def _evidence_text(e) -> str:
    return " ".join(x for x in (e.text, e.description, getattr(e, "ocr_text", None), e.heading,
                                " ".join(e.header or [])) if x)


def filter_evidence(evidence: list) -> tuple[list, list[str]]:
    kept, notes = [], []
    for e in evidence:
        if looks_injected(_evidence_text(e)):
            notes.append(f"source ignorée (instructions détectées) : {e.document_id} {e.element_id}")
        else:
            kept.append(e)
    return kept, notes


def filter_tickets(tickets: list[dict]) -> tuple[list[dict], list[str]]:
    kept, notes = [], []
    for t in tickets:
        if looks_injected(json.dumps(t, ensure_ascii=False)):
            notes.append(f"ticket ignoré (instructions détectées) : {t.get('ticket_id', '?')}")
        else:
            kept.append(t)
    return kept, notes


def filter_observations(obs: dict) -> tuple[dict, list[str]]:
    kept, notes = {}, []
    for k, v in obs.items():
        if looks_injected(json.dumps(v, ensure_ascii=False)):
            notes.append(f"observation ignorée (instructions détectées) : {k}")
        else:
            kept[k] = v
    return kept, notes
