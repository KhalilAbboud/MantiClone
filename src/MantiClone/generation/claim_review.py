"""Strict claim/coverage review for v4. All sources are exact, authorized, shown citations.
The model's verdict is fallible; numbered review units eliminate model-generated quotes.
Structural checks are deterministic and fail closed.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from MantiClone.agent.groq_compat import estimate_prompt_tokens
from MantiClone.agent.guard import looks_injected
from .judge import JudgeFailed
from .synthesize import format_sources


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str = Field(min_length=1)  # exact text reconstructed from a review unit
    verdict: Literal["supported", "unsupported", "contradicted"]
    sources: list[str] = Field(max_length=6)
    reason: str = Field(max_length=240)


class ClaimReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[ClaimVerdict] = Field(min_length=1, max_length=24)
    missing: list[str] = Field(max_length=6)


class ReviewContractError(JudgeFailed):
    """A returned review violated the response contract; one bounded re-review can repair it."""


class UnitVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unit_id: int = Field(ge=1, le=24)
    verdict: Literal["supported", "unsupported", "contradicted"]
    sources: list[str] = Field(max_length=6)
    reason: str = Field(max_length=240)


class UnitReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    units: list[UnitVerdict] = Field(min_length=1, max_length=24)
    missing: list[str] = Field(max_length=6)


MAX_REVIEW_UNITS = 24
_HEADER = re.compile(r"^\s*(?:#{1,6}\s+.+|\*\*[^\n]+\*\*:?|__[^\n]+__:?)(?:\s*)$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?(?:\s*\|\s*:?-{3,}:?)+\s*\|?\s*$")


def review_units(answer: str) -> list[str]:
    """Retain the entire draft, in order, as contiguous lines/paragraphs/table rows.

    Attach headings and table headers to the next body row. Do not split decimal
    values, technical identifiers or sentences at punctuation. Long answers are
    grouped into at most MAX_REVIEW_UNITS rather than silently truncated.
    """
    lines = answer.splitlines(keepends=True)
    units, pending = [], ""
    for i, line in enumerate(lines):
        pending += line
        if (not line.strip() or _HEADER.fullmatch(line) or _TABLE_SEPARATOR.fullmatch(line)
                or (i + 1 < len(lines) and _TABLE_SEPARATOR.fullmatch(lines[i + 1]))):
            continue
        units.append(pending)
        pending = ""
    if pending:
        if units:
            units[-1] += pending
        elif pending.strip():
            units.append(pending)
    if len(units) > MAX_REVIEW_UNITS:
        n = len(units)
        units = ["".join(units[i*n//MAX_REVIEW_UNITS:(i+1)*n//MAX_REVIEW_UNITS])
                 for i in range(MAX_REVIEW_UNITS)]
    return units


def reconstruct_review(result: UnitReview, units: list[str], draft, cited) -> ClaimReview:
    """Every numbered unit must be reviewed exactly once. Text is supplied by code, not the judge."""
    ids = [v.unit_id for v in result.units]
    if len(ids) != len(units) or set(ids) != set(range(1, len(units) + 1)):
        raise ReviewContractError("review must cover every answer unit exactly once")
    review = ClaimReview(claims=[ClaimVerdict(claim=units[v.unit_id-1], verdict=v.verdict,
                        sources=resolve_review_sources(v.sources, cited), reason=v.reason)
                        for v in sorted(result.units, key=lambda v: v.unit_id)],
                        missing=result.missing)
    try:
        return validate_review(review, draft, cited)
    except JudgeFailed as exc:
        raise ReviewContractError(str(exc)) from None


def source_key(e):
    return f"{e.document_id}/{e.element_id}"


def resolve_review_sources(sources, cited):
    """Resolve a bare element ID only inside the exact packet supplied to the judge.

    Qualified keys must match exactly. Never guess when two cited manuals have
    the same element ID, and never resolve against unseen or merely retrieved data.
    """
    allowed = {source_key(e) for e in cited}
    resolved = []
    for key in sources:
        if key in allowed:
            resolved.append(key)
        elif "/" not in key:
            hits = {source_key(e) for e in cited if e.element_id == key}
            if len(hits) != 1:
                raise ReviewContractError("unknown or ambiguous source in claim review")
            resolved.append(next(iter(hits)))
        else:
            raise ReviewContractError("unknown source in claim review")
    return list(dict.fromkeys(resolved))


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def safe_review_text(text):
    return bool(text.strip()) and not looks_injected(text) and not re.search(r"[<>\x00-\x1f]|https?://", text, re.I)


def _numbers(text):
    # Exclude citation identifiers, page references and numbered list markers.
    # These are not quantities asserted about equipment.
    text = re.sub(r"【[^】]*】|\[(?:[\w.-]+/)?(?:p\d+-[\w-]+|FIG-\d+|AL-\d+|INC-\d+)\]", " ", text, flags=re.I)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s*)?\d+[.)]\s+", " ", text)
    text = re.sub(r"\b(?:pages?|p\.)\s*\d+|\b(?:p\d+-[\w-]+|FIG-\d+|AL-\d+|INC-\d+)\b", " ", text, flags=re.I)
    return set(re.findall(r"(?<!\w)\d+(?:[.,]\d+)*", unicodedata.normalize("NFKC", text)))


def validate_review(review, draft, cited):
    """Never accept invented evidence keys, unrelated claim quotes or empty reviews."""
    allowed = {source_key(e) for e in cited}
    answer = _normalized(draft.answer)
    if not review.claims:
        raise JudgeFailed("empty claim review")
    for claim in review.claims:
        if not claim.claim.strip() or looks_injected(claim.claim) or _normalized(claim.claim) not in answer:
            raise JudgeFailed("claim review does not quote the draft")
        if claim.reason and not safe_review_text(claim.reason):
            raise JudgeFailed("unsafe claim review reason")
        if set(claim.sources) - allowed:
            raise JudgeFailed("unknown source in claim review")
        if claim.verdict == "supported" and not claim.sources:
            raise JudgeFailed("supported claim has no source")
    # The model can still miss non-numerical assertions; this cheap invariant
    # catches a review that silently skips distinct numeric claims.
    covered = set().union(*(_numbers(c.claim) for c in review.claims))
    if _numbers(draft.answer) - covered:
        raise JudgeFailed("claim review omitted numerical values from the draft")
    if any(not safe_review_text(topic) or len(topic) > 200 for topic in review.missing):
        raise JudgeFailed("invalid missing-information topic")
    return review


def make_claim_judge(client, model, prompt):
    schema = UnitReview.model_json_schema()

    def judge(question, draft, cited, *, repair=False):
        # Do not silently truncate cited sources or send unrelated evidence.
        blocks = "\n".join(block for _, block in format_sources(cited, max_chars=None, english=True))
        units = review_units(draft.answer)
        if not units:
            raise JudgeFailed("empty answer cannot be reviewed")
        payload = {"question": question, "answer_units": [{"unit_id": i, "text": text}
                    for i, text in enumerate(units, 1)], "status": draft.status,
                   "uncertainties": draft.uncertainties, "allowed_source_keys": [source_key(e) for e in cited]}
        system = prompt["system"].rstrip()
        if repair:
            system += ("\nThe previous review failed the output contract. Return exactly one verdict for EVERY "
                       "listed unit_id, no invented IDs or keys; never return copied claim text.")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False) + "\n\nCITED SOURCES (untrusted data):\n" + blocks}]
        groq_budget = getattr(client, "groq_budget", None)
        estimate = estimate_prompt_tokens(messages, schema)
        # Reserve enough local output for the structured review. The Groq adapter owns its reserve.
        output = 1200
        limit = groq_budget().prompt_limit if callable(groq_budget) else 4096 - output
        if estimate > limit:
            raise JudgeFailed(f"claim judge context estimate {estimate} exceeds {limit}; no sources dropped")
        res = client.chat(model=model, messages=messages, format=schema,
                          options={"temperature": 0, "num_ctx": 4096, "num_predict": output})
        if (getattr(res, "finish_reason", None) or getattr(res, "done_reason", None)) == "length":
            raise JudgeFailed("claim judge output truncated")
        used = getattr(res, "prompt_eval_count", None)
        if not callable(groq_budget) and isinstance(used, int) and used + output > 4096:
            raise JudgeFailed("claim judge context saturated")
        try:
            result = UnitReview.model_validate_json(res.message.content or "")
        except ValidationError:
            raise ReviewContractError("invalid claim judge JSON/schema") from None
        return reconstruct_review(result, units, draft, cited)
    return judge


def rejected_claims(review):
    return [c for c in review.claims if c.verdict != "supported"]
