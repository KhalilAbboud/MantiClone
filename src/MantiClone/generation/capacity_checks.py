"""Conservative check for explicit device-capacity ranges, not a general numeric judge.

Only unqualified device-wide count questions, one manual, explicit scaling ranges
and unqualified total/maximum claims are handled. Do not infer multipliers or
choose between conflicting ranges. Other cases remain the semantic judge's job.
"""
import re
import unicodedata

_UNITS = r"ports|slots|channels|drives|bays|modules"
_QUESTION = re.compile(
    rf"^\s*how many\s+(?:(?:fibre channel|fiber channel|fc|logical)\s+)?(?P<unit>{_UNITS})\s+"
    r"(?:does|can)\s+(?P<device>[^?]+?)\s+(?:support|provide|accommodate|handle)\s*[?.!]?\s*$", re.I)
# Exclude questions about individual components/configurations rather than the device.
_QUALIFIED = re.compile(r"\b(?:per|each|single|one|base|initial|installed|active|enabled|licensed|physical|connector|transceiver|line card|linecard|adapter|module|card|sfp|qsfp)\b", re.I)
_RANGE = re.compile(
    rf"\bscal(?:es|ing)\s+from\s+(?:a\s+base\s+configuration\s+of\s+)?"
    rf"(?P<minimum>\d+)\s+(?P<unit>{_UNITS})\s+to\s+(?P<maximum>\d+)\s+(?P=unit)\b"
    r"(?!\s+(?:per|each|in each|on each|for each|with each|per-card)\b)", re.I)
_TOTAL = re.compile(
    rf"\b(?:total\s+of|maximum\s+of|up\s+to)\s+(?P<count>\d+)\s+"
    rf"(?:(?:fibre channel|fiber channel|fc|logical)\s+)?(?P<unit>{_UNITS})\b"
    r"(?!\s+(?:per|each|via|using|through|with|on|for|in each)\b)", re.I)


def _plain(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def capacity_errors(question, answer, shown):
    question = _plain(question)
    q = _QUESTION.fullmatch(question)
    if not q or _QUALIFIED.search(q["device"]) or len({e.document_id for e in shown}) != 1:
        return []
    unit = q['unit'].casefold()
    ranges = []
    for e in shown:
        # Only manual text, not OCR/model-generated descriptions or linked figures.
        if e.modality not in ('text', 'table_row'):
            continue
        for m in _RANGE.finditer(_plain(e.text)):
            lo, hi = int(m['minimum']), int(m['maximum'])
            if m['unit'].casefold() == unit and 0 < lo < hi:
                ranges.append((lo, hi, e))
    # Ambiguous or competing ranges are left to semantic review.
    if len({(lo, hi) for lo, hi, _ in ranges}) != 1:
        return []
    lo, hi, e = ranges[0]
    # Only check explicit totals/maxima, not partial component counts or
    # installed configurations. Connector counts must remain a separate metric.
    answer = _plain(answer)
    for m in _TOTAL.finditer(answer):
        if m['unit'].casefold() != unit or int(m['count']) == hi:
            continue
        # A correction may explicitly reject a previous total.
        if re.search(r"\b(?:not|rather than|instead of)\s+(?:a\s+|the\s+)?$",
                     answer[max(0, m.start()-40):m.start()], re.I):
            continue
        return [f"Recheck the stated total/maximum {unit}: shown source "
                f"{e.document_id}/{e.element_id} explicitly states scaling from {lo} to {hi} {unit}. "
                "Distinguish device capacity from component, connector and base-configuration counts; cite the supporting source."]
    return []
