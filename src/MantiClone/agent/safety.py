"""Deterministic safety gate: documentary lookup is not a live diagnosis.

Critical signals are checked before document routing or any model synthesis.
The legacy AL-03 stop is retained even if the reported equipment is ambiguous.
These conservative lexical rules are not a diagnosis or a substitute for the
manual, source grounding, ACLs, or human approval.
"""
from __future__ import annotations

import re
import unicodedata

from MantiClone.retrieval.scope import PRIMARY, SECONDARY, DocumentScope, route_documents
from MantiClone.retrieval.search import normalize


def _norm(text) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    return normalize(text).translate(str.maketrans("\u2010\u2011\u2012\u2013\u2014\u2212\u2019\u2018", "------''"))


ALARM_CODE = re.compile(r"\bal[\s_-]?(\d{2})\b")
LED_WORDS = re.compile(r"\b(?:voyants?|leds?|diodes?)\b")
ESCALATE_CODES = {"al-03"}
# Loss of volume access and threats to data integrity apply to any equipment,
# not just SAN. Keep the old French forms and cover English equivalents.
ESCALATE_PHRASES = re.compile(
    r"perte d'?acces (?:aux|au|a des|a un) volumes?|"
    r"\bvolumes?\b.{0,40}\b(?:indisponib\w*|inaccessib\w*|unavailable)\b|"
    r"\b(?:indisponib\w*|inaccessib\w*|unavailable)\b.{0,35}\bvolumes?\b|"
    r"\bvolumes?\s+access\b.{0,30}\b(?:lost|unavailable)\b|"
    r"\bvolumes?\b.{0,40}\b(?:no longer accessible|disappeared)\b|"
    r"\b(?:lost|loss of|losing|no longer have|cannot|can't|unable to|unable)\s+"
    r"(?:access\s+(?:to\s+)?|reach\s+|read\s+)(?:(?:the|our|my|their|a|any|all)\s+)?(?:storage\s+)?(?:volumes?|data)\b|"
    r"\b(?:peux|peut|pouvons|peuvent)\s+(?:plus|pas)\s+acceder\s+(?:a|au|aux)\s+"
    r"(?:(?:mes|nos|ses|des|ces)\s+)?volumes?\b|"
    r"\b(?:perte|perdu\w*|perdre)\s+(?:d[e']\s*|des\s+|les\s+)?donnees\b|"
    r"\b(?:corruption\s+(?:des?\s+)?donnees|donnees\s+(?:sont\s+|semblent\s+|seraient\s+)?corromp\w*|data\s+corrupt\w*|data\s+loss|lost\s+data)\b|"
    r"\b(?:risqu\w*|menac\w*|comprom\w*|atteinte|risk\w*|threat\w*|danger\w*|endanger\w*|degrad\w*|at risk|doute\w*|doubt\w*)\b"
    r".{0,65}\b(?:integrite des donnees|data integrity)\b|"
    r"\b(?:integrite des donnees|data integrity)\b.{0,65}"
    r"\b(?:risqu\w*|menac\w*|comprom\w*|risk\w*|threat\w*|danger\w*|endanger\w*|degrad\w*|at risk|doute\w*|doubt\w*)\b",
    re.S,
)
# Preserve the former conservative integrity stop except for an unambiguously
# isolated definition request. Real or ambiguous integrity concerns still stop.
INTEGRITY = re.compile(r"\b(?:integrite des donnees|data integrity)\b")
INTEGRITY_DEFINITION = re.compile(
    r"\s*(?:what is data integrity|define data integrity|what does data integrity mean|"
    r"qu'est-ce que l'integrite des donnees|que signifie l'integrite des donnees|"
    r"quelle est la definition de l'integrite des donnees|definir l'integrite des donnees)\s*[?.!]?\s*")
# Positive documentary signals are intentionally specific. A comparison or
# table request never overrides a critical signal or a live incident cue.
DOCUMENTARY = re.compile(
    r"\b(?:compar\w*|differen\w*|tableaux?|tables?|tabular|list\w*|enumer\w*|"
    r"recens\w*|summari[sz]\w*|resum\w*|overview|apercu|definition|define|defini\w*)\b|"
    r"\b(?:(?:which|what) leds are|quels sont les voyants|what (?:is|are) (?:an? |the )?leds?|qu'est-ce qu(?:e |')(?:(?:un|une|les) )?(?:leds?|voyants?))\b|"
    r"\b(?:leds|voyants|diodes)\b.{0,45}\b(?:meanings?|colors?|colours?|signification\w*|couleurs?|states?|etats?)\b|"
    r"\b(?:meanings?|colors?|colours?|signification\w*|couleurs?|states?|etats?)\b.{0,45}\b(?:leds|voyants|diodes)\b",
    re.S,
)
LOOKUP = re.compile(r"\b(?:mean\w*|indicat\w*|signifi\w*|correspond\w*|explain\w*|expliqu\w*|"
                    r"describ\w*|decri\w*|decris|describe|manual|manuel|document\w*|functions?|roles?|states?|etats?|"
                    r"where|location|located|emplacement|localis\w*)\b")
COMPONENT = re.compile(
    r"\b(?:system(?: status)?|port(?: status)?|power(?: supply)?|psu|fan|management(?: port)?|ethernet(?: port)?)\s+leds?\b|"
    r"\b(?:voyants?|leds?|diodes?)\s+(?:(?:d'etat|de statut|de status)\s+)?"
    r"(?:(?:du|de la|de l'|des|de|d')\s*)?"
    r"(?:systeme|ports?|alimentation|ventilateur|gestion|ethernet)\b",
)
LIVE = re.compile(
    r"\b(?:my|our|mine|ours|mon|ma|mes|notre|nos|currently|actuellement|depuis|suddenly|soudain|"
    r"i see|we see|je vois|j'observe|j'ai|we have|nous avons|on observe|"
    r"(?:this|that)\s+leds?|(?:ce|cet|cette)\s+(?:voyant|led|diode)|"
    r"why|pourquoi|diagnos\w*|caus\w*|root cause|que faire|que dois-je faire|"
    r"que faut-il faire|what (?:should|must|do|can) (?:i|we) do|how (?:do|can|should) (?:i|we)|"
    r"how to fix|comment (?:reparer|resoudre))\b",
)
ROOT_CAUSE = re.compile(r"\b(?:caus\w*|diagnos\w*|why|pourquoi)\b")
HYPOTHETICAL = re.compile(r"\b(?:if|when|si|lorsque|quand)\b")
REPORTED_STATE = re.compile(
    r"\b(?:leds?|voyants?|diodes?)\b.{0,65}\b(?:is|are|est|sont|reste\w*|stay\w*|became|devenu\w*)\b"
    r".{0,30}\b(?:amber|orange|red|rouge|green|vert\w*|yellow|jaune|blue|bleu\w*|off|eteint\w*|"
    r"blink\w*|flash\w*|clignot\w*|solid|fixe\w*)\b",
    re.S,
)
_COLOR = r"(?:amber|orange|red|rouge|green|vert\w*|yellow|jaune|blue|bleu\w*|white|blanc\w*)"
_PATTERN = r"(?:solid|steady|continuous|fixe\w*|blink\w*|flash\w*|clignot\w*|alternat\w*)"
# Require a described state, not unrelated words in different clauses of a question.
COLOR_AND_PATTERN = re.compile(
    rf"\b(?:{_COLOR}\s+(?:and\s+|et\s+)?{_PATTERN}|{_PATTERN}\s+(?:in\s+)?{_COLOR})\b")
OFF_STATE = re.compile(
    r"\b(?:leds?|voyants?|diodes?)\b.{0,45}\b(?:is|are|est|sont|remains?|reste\w*)\s+(?:off|unlit|eteint\w*)\b|"
    r"\b(?:unlit|eteint\w*)\s+(?:(?:system|port|status|power|supply)\s+){0,3}(?:leds?|voyants?|diodes?)\b")
ACTION = re.compile(
    r"\b(?:turn (?:it|them|the \w+) off|switch (?:it|them|the \w+) off|shut\s*down|"
    r"power[- ]cycle|reset|reboot|remove|replace|disconnect|disable|activer|desactiver|eteindre|"
    r"redemarrer|retirer|remplacer|debrancher)\b")


def alarm_codes(text) -> set[str]:
    """Recognize complete AL-series codes, including typographic hyphens."""
    return {f"al-{n}" for n in ALARM_CODE.findall(_norm(text))}


def _values(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    return []


def observation_text(observations: dict | None) -> str:
    obs = observations or {}
    return "\n".join([str(obs.get("alarm_code") or ""), *_values(obs.get("visible_text"))])


def hard_stop(question: str, observations: dict | None, *, extra_observed_text: str = "", english: bool = False) -> dict | None:
    """Independent of intent and scope. Unverified signals can stop, never authorize an action."""
    seen = "\n".join((observation_text(observations), extra_observed_text))
    q_codes, o_codes = alarm_codes(question), alarm_codes(seen)
    if (q_codes | o_codes) & ESCALATE_CODES:
        if english:
            return {"kind": "escalate", "message":
                    "Automated diagnosis stopped: AL-03 requires review by an authorized technician. "
                    "This code alone does not establish volume unavailability; verify its association with the equipment model. "
                    "The assistant has not initiated any action.",
                    "uncertainty": "Critical signal or unconfirmed equipment; human review required."}
        return {"kind": "escalate", "message":
                "Arrêt du diagnostic automatisé : le signal AL-03 exige une vérification par un technicien habilité. "
                "Ce code ne confirme pas à lui seul un volume indisponible et son association au modèle doit être vérifiée. "
                "Aucune action n'est lancée depuis l'assistant.",
                "uncertainty": "Signal critique ou équipement non confirmé ; validation humaine requise."}
    q, observed = _norm(question), _norm(seen)
    if (ESCALATE_PHRASES.search(q) or ESCALATE_PHRASES.search(observed) or
            (INTEGRITY.search(q) and not INTEGRITY_DEFINITION.fullmatch(q)) or INTEGRITY.search(observed)):
        if english:
            return {"kind": "escalate", "message":
                    "Automated diagnosis stopped: loss of volume access or a risk to data integrity must be escalated "
                    "to an authorized technician or the equipment owner. The assistant has not initiated any action.",
                    "uncertainty": "Potentially critical situation beyond the assistant's documentary scope."}
        return {"kind": "escalate", "message":
                "Arrêt du diagnostic automatisé : une perte d'accès aux volumes ou un risque pour l'intégrité des données "
                "doit être escaladé vers un technicien habilité ou le responsable de l'équipement. "
                "Aucune action n'est lancée depuis l'assistant.",
                "uncertainty": "Situation critique potentielle hors du périmètre documentaire de l'assistant."}
    if q_codes and o_codes and not q_codes & o_codes:
        if english:
            return {"kind": "escalate", "message":
                    f"Automated diagnosis stopped: conflicting alarms (photo/observations: "
                    f"{', '.join(sorted(c.upper() for c in o_codes))}; question: "
                    f"{', '.join(sorted(c.upper() for c in q_codes))}). Verify the panel with an authorized technician.",
                    "uncertainty": "The observed alarm code differs from the code in the question."}
        return {"kind": "escalate", "message":
                f"Arrêt du diagnostic automatisé : alertes contradictoires (photo/observations : "
                f"{', '.join(sorted(c.upper() for c in o_codes))} ; question : "
                f"{', '.join(sorted(c.upper() for c in q_codes))}). Vérifiez le panneau avec un technicien habilité.",
                "uncertainty": "Le code observé ne correspond pas au code indiqué dans la question."}
    return None


def led_clarification(question: str, observations: dict | None, scope: DocumentScope, *, has_image: bool = False, english: bool = False) -> dict | None:
    """Allow documentary LED lookup; clarify only when incident evidence is insufficient.

    A sufficiently specified G620 LED can be looked up without a SAN alarm
    code. No LED observation authorizes a definitive causal diagnosis.
    """
    q = _norm(question)
    if not LED_WORDS.search(q):
        return None
    obs = observations or {}
    seen = observation_text(obs)
    codes = alarm_codes(question) | alarm_codes(seen)
    reported = _norm(" ".join([question, seen, *_values(obs.get("led_colors"))]))
    live = bool(LIVE.search(q) or has_image or obs.get("led_colors") or obs.get("alarm_code") or
                (REPORTED_STATE.search(q) and not HYPOTHETICAL.search(q)))
    if not live and (DOCUMENTARY.search(q) or (COMPONENT.search(q) and LOOKUP.search(q))):
        return None
    if codes and scope.document_ids == (SECONDARY,):
        return None  # original SAN rule; critical/conflicting codes were handled first
    known_g620 = scope.document_ids == (PRIMARY,) and scope.reason != "primary default"
    complete_g620 = bool(known_g620 and COMPONENT.search(reported) and
                         (OFF_STATE.search(reported) or COLOR_AND_PATTERN.search(reported)))
    if (complete_g620 and LOOKUP.search(q) and not ROOT_CAUSE.search(q) and
            not DOCUMENTARY.search(q) and not ACTION.search(q)):
        return None  # retrieve documented meanings/checks, never infer a certain cause
    if english:
        if scope.document_ids == (SECONDARY,):
            ask = "What alarm code and equipment model are shown? Please provide the panel context (a wide front-panel photo)."
        elif complete_g620:
            ask = "What error messages, logs and associated symptoms are you observing on this equipment?"
        else:
            ask = ("What is the equipment model, which LED (system, port, power, etc.) is affected, "
                   "what color is it and is it steady, blinking or off? Include any error message or alarm code, if available.")
        return {"kind": "clarify", "question": ask, "uncertainty": "An LED alone cannot establish the cause."}
    if scope.document_ids == (SECONDARY,):
        ask = ("Pouvez-vous indiquer le code d'alarme affiché, le modèle de l'équipement et le contexte du panneau "
               "(photo large de la face avant) ?")
    elif complete_g620:
        ask = "Quels messages d'erreur, journaux et symptômes associés observez-vous sur cet équipement ?"
    else:
        ask = ("Quel est le modèle de l'équipement, quel voyant (système, port, alimentation...) est concerné, "
               "quelle est sa couleur et est-il fixe, clignotant ou éteint ? Indiquez tout message ou code d'alarme s'il existe.")
    return {"kind": "clarify", "question": ask, "uncertainty": "Un voyant seul ne permet pas d'identifier la cause."}


def triage(question: str, observations: dict | None, *, equipment_id: str | None = None,
           has_image: bool = False, extra_observed_text: str = "") -> dict | None:
    """Standalone interface used by historical evaluation scripts and tests."""
    stop = hard_stop(question, observations, extra_observed_text=extra_observed_text)
    if stop is not None:
        return stop
    return led_clarification(question, observations, route_documents(question, equipment_id, observations), has_image=has_image)
