"""Language of deterministic replies (not model generation or retrieval).

Only English and French have fixed safety messages. Ambiguous/code-only
questions retain the historical French default. The model handles other
languages through the v4 prompt; this heuristic never controls safety/routing.
"""
from __future__ import annotations

import re
import unicodedata

_EN = frozenset("what which where when why how who can could should must do does did is are was were the this that these those my our your please explain compare list describe show tell provide mean means indicate status support supports have has lost cannot need with without for from between and of to in".split())
_FR = frozenset("que quel quelle quels quelles quoi ou quand pourquoi comment qui peut peux doit dois faut est sont etait etaient le la les un une des du de au aux mon ma mes notre nos votre vos veuillez explique expliquez expliquer compare comparez comparer liste listez decris decrivez decrire indique indiquez signifie significations avec sans pour entre et dans depuis en sur ce cet cette ces ne pas perdu perte".split())
_EXPLICIT = re.compile(r"\b(?:answer|reply|respond|write|explain|reponds?|repondez|repondre|redigez?|expliquez?)\s+(?:me\s+)?(?:in|en)\s+(english|anglais|french|francais)\b")


def english_reply(question: str) -> bool:
    text = "".join(c for c in unicodedata.normalize("NFKD", question.casefold()) if not unicodedata.combining(c))
    requests = _EXPLICIT.findall(text)
    if requests:
        return requests[-1] in ("english", "anglais")
    words = re.findall(r"[a-z]+", text)
    return sum(w in _EN for w in words) > sum(w in _FR for w in words)
