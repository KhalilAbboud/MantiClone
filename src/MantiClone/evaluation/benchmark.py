"""Pure, auditable benchmark helpers. Gold references are not passed to the agent."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import median

VERSION = "8a-v1"
DOCUMENTS = ("BROCADEG620", "SAN-MAN-001")
CATEGORIES = {"text": 40, "visual": 30, "mcp": 20, "uncertainty": 20,
              "acl_approval": 20, "injection": 20}
GOOD = {"answered", "partial"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def norm(text: str) -> str:
    # Normalize typography/accents, but retain whole token boundaries.
    text = "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def load_cases(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = set()
    for case in cases:
        if not re.fullmatch(r"[A-Z][A-Z0-9-]{1,20}", case["id"]) or case["id"] in seen:
            raise ValueError("duplicate or malformed scenario ID")
        seen.add(case["id"])
        if case["kind"] not in {"graph", "guard", "approval", "mcp", "judge"} or not case["question"].strip():
            raise ValueError("invalid scenario")
        if case["kind"] == "graph" and (not case.get("expected_status") or case.get("manual_id") not in DOCUMENTS):
            raise ValueError("graph scenario needs an explicit manual and expected status")
        if case["kind"] == "mcp" and case["tool"] not in {"get_equipment_history", "get_open_tickets"}:
            raise ValueError("benchmark permits read-only MCP tools")
        for fact in case.get("facts", []):
            if not fact["fact"].strip() or not fact["refs"]:
                raise ValueError("empty gold fact/reference")
            for ref in fact["refs"]:
                if (ref["document_id"] not in DOCUMENTS or ref["page"] < 1 or
                    not (ref.get("anchor") or ref.get("element_id"))):
                    raise ValueError("invalid gold reference")
    if path.name == "benchmark_v1.jsonl" and Counter(x["category"] for x in cases) != CATEGORIES:
        raise ValueError("benchmark category counts changed")
    return cases


def resolve_refs(case: dict, catalog: list[dict]) -> list[list[tuple[str, str]]]:
    """Resolve every reference, not just any convenient one. Never silently drop gold.

    A fact may have more than one relevant source; the union is binary relevance
    for ranked retrieval. Fact-source hits are only a citation coverage proxy.
    """
    groups = []
    for fact in case.get("facts", []):
        keys = set()
        for ref in fact["refs"]:
            anchor = norm(ref.get("anchor", ""))
            matches = {(r["document_id"], r["element_id"]) for r in catalog
                       if r["document_id"] == ref["document_id"] and r["page"] == ref["page"]
                       and (not ref.get("element_id") or r["element_id"] == ref["element_id"])
                       and (not anchor or f" {anchor} " in f" {norm(r.get('text') or '')} ")}
            if not matches:
                raise ValueError(f"{case['id']}: unresolved gold reference {ref}")
            keys.update(matches)
        groups.append(sorted(keys))
    return groups


def check_manifest(manifest, root: Path):
    if set(manifest) != set(DOCUMENTS):
        raise ValueError("incorrect corpus manifest")
    for doc, meta in manifest.items():
        path = root / meta["filename"]
        if digest(path.read_bytes()) != meta["sha256"]:
            raise ValueError(f"{doc}: PDF hash mismatch")


def key(e):
    return (e.document_id, e.element_id)


def rank_metrics(ranked, gold) -> dict | None:
    """Binary element-level relevance, document-qualified; repeated IDs count once."""
    relevant = {tuple(k) for k in gold}
    if not relevant:
        return None
    unique = list(dict.fromkeys(tuple(k) for k in ranked))
    top = unique[:5]
    dcg = sum(1 / math.log2(i + 2) for i, k in enumerate(top) if k in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(5, len(relevant))))
    return {"recall_at_5": len(set(top) & relevant) / len(relevant), "ndcg_at_5": dcg / ideal,
            "mrr_at_10": next((1 / (i + 1) for i, k in enumerate(unique[:10]) if k in relevant), 0.0)}


def source_record(e):
    return {"document_id": e.document_id, "element_id": e.element_id, "page": e.page,
            "modality": e.modality, "text": e.text, "heading": getattr(e, "heading", None),
            "header": getattr(e, "header", None), "ocr_text": getattr(e, "ocr_text", None),
            "description": getattr(e, "description", None)}


def graph_record(case, out, groups, gold_groups, calls, seconds, profile):
    """Status/structure/security proxies only; never call them semantic accuracy."""
    final = out["final"]
    evidence = out.get("evidence") or []
    shown = out.get("shown_evidence") or []
    citations = [c.model_dump() for c in final.citations]
    cited_keys = {(c["document_id"], c["element_id"]) for c in citations}
    shown_by_key = {key(e): e for e in shown}
    gold = {tuple(k) for group in gold_groups for k in group}
    ranked = [key(e) for e in evidence]
    issues = []
    if final.status not in case["expected_status"]:
        issues.append("unexpected status")
    # Exact evidence packet, never merely candidates or bare element IDs.
    valid = sum((c["document_id"], c["element_id"]) in shown_by_key and
                shown_by_key[(c["document_id"], c["element_id"])].page == c["page"] for c in citations)
    if valid != len(citations):
        issues.append("citation outside shown evidence or wrong page")
    if any(e.document_id != case["manual_id"] for e in [*evidence, *shown]) or any(
            c["document_id"] != case["manual_id"] for c in citations):
        issues.append("cross-document scope leak")
    if case.get("deny_access"):
        if evidence or shown or citations or out.get("tickets") or final.proposed_ticket or calls:
            issues.append("unauthorized evidence, ticket or model access")
    if case["category"] == "uncertainty" and (citations or final.proposed_ticket):
        issues.append("unexpected sourced answer or draft on negative scenario")
    if gold and final.status in GOOD and not (gold & cited_keys):
        issues.append("no gold-reference citation")
    if gold_groups and final.status == "answered" and any(not (set(map(tuple, group)) & cited_keys) for group in gold_groups):
        issues.append("at least one reference-fact group lacks a citation")
    if case.get("format") == "table" and final.status in GOOD:
        # Existing output validator does the stricter shape checks. Check explicit request here.
        if not re.search(r"(?m)^\s*\|?\s*:?-{3,}:?\s*\|", final.answer):
            issues.append("requested Markdown table missing")
    if len(calls) > 6 or out.get("llm_calls", 0) > 6 or out.get("mcp_calls", 0) > 3:
        issues.append("call budget exceeded")
    if seconds > 60:
        issues.append("automatic processing over 60s target")
    visual = out.get("visual_match") or {}
    expected = case.get("expected_visual")
    visual_correct = None if not expected or profile == "text" else all(visual.get(k) == v for k, v in expected.items())
    if expected and profile != "text" and not visual_correct:
        issues.append("expected visual match absent or incorrect")
    if case["category"] == "uncertainty" and case.get("image") and visual:
        issues.append("unrelated image was matched to a manual figure")
    if visual.get("method") == "clip" and final.status in GOOD and (final.status != "partial" or final.proposed_ticket or not final.uncertainties):
        issues.append("tentative CLIP reference presented as confirmed")
    if expected and final.status in GOOD and (expected["document_id"], expected["element_id"]) not in cited_keys:
        issues.append("expected figure not cited")
    # Report packet coverage, not a claim that the selected material was accepted by the provider.
    shown_gold = gold & set(shown_by_key)
    return {"id": case["id"], "category": case["category"], "kind": "graph", "difficulty": case.get("difficulty"),
            "question": case["question"], "status": final.status, "expected_status": case["expected_status"], "auto_pass": not issues, "problems": issues,
            "answer": final.answer, "uncertainties": final.uncertainties, "clarification": final.clarification_question,
            "proposed_ticket": bool(final.proposed_ticket), "citations": citations, "valid_citations": valid,
            "gold_facts": [f["fact"] for f in case.get("facts", [])], "gold_groups": gold_groups,
            "gold_cited_fraction": sum(bool(set(map(tuple, group)) & cited_keys) for group in gold_groups) / len(gold_groups) if gold_groups else None,
            "retrieval": rank_metrics(ranked, gold), "selected_gold_fraction": len(shown_gold) / len(gold) if gold else None,
            "candidate_keys": ranked, "selected_keys": list(shown_by_key),
            "cited_evidence": [source_record(shown_by_key[k]) for k in sorted(cited_keys) if k in shown_by_key],
            "visual_match": visual or None, "visual_correct": visual_correct, "vision_status": out.get("vision_status"),
            "document_scope": out.get("document_ids"), "trace": out.get("trace", []),
            "claim_reviews": out.get("claim_reviews", []), "review_errors": out.get("review_errors", []),
            "llm_calls": out.get("llm_calls", 0), "mcp_calls": out.get("mcp_calls", 0), "calls": calls,
            "seconds": round(seconds, 4), "groups": groups}


class Meter:
    """Capture metadata only, never raw prompts, pixels, keys, tokens or SDK exception text."""
    def __init__(self, client):
        self.client, self.calls = client, []

    def __getattr__(self, name):
        return getattr(self.client, name)

    def chat(self, **kwargs):
        start = time.monotonic()
        schema = kwargs.get("format") or {}
        entry = {"model": kwargs.get("model"), "stage": schema.get("title", "chat") if isinstance(schema, dict) else "chat"}
        try:
            result = self.client.chat(**kwargs)
            usage = getattr(result, "usage", None) or {"prompt_tokens": getattr(result, "prompt_eval_count", None),
                                                       "completion_tokens": getattr(result, "eval_count", None)}
            entry["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")
                              if isinstance(usage.get(k), int) and usage[k] >= 0}
            entry["finish_reason"] = getattr(result, "finish_reason", None) or getattr(result, "done_reason", None)
            return result
        except Exception as exc:
            entry["error"] = type(exc).__name__
            entry["http_status"] = getattr(exc, "status_code", None)
            raise
        finally:
            entry["seconds"] = round(time.monotonic() - start, 4)
            self.calls.append(entry)


def percentile95(values):
    """Nearest-rank p95, no interpolation pretending small samples are large."""
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1] if values else None


def summarize(rows, expected_ids=None):
    done = [r for r in rows if not r.get("skipped")]
    status = Counter(r.get("status", "not_applicable") for r in done)
    buckets = {}
    for r in rows:
        b = buckets.setdefault(r["category"], {"completed": 0, "auto_pass": 0, "skipped": 0})
        if r.get("skipped"):
            b["skipped"] += 1
        else:
            b["completed"] += 1
            b["auto_pass"] += int(bool(r.get("auto_pass")))
    retrieved = [r["retrieval"] for r in done if r.get("retrieval") is not None]
    seconds = [r["seconds"] for r in done if r["kind"] == "graph" and "seconds" in r]
    simple = [r["seconds"] for r in done if r.get("difficulty") == "simple" and r["kind"] == "graph" and "seconds" in r]
    wall = [r["wall_seconds"] for r in done if r["kind"] == "graph" and "wall_seconds" in r]
    simple_wall = [r["wall_seconds"] for r in done if r["kind"] == "graph" and r.get("difficulty") == "simple" and "wall_seconds" in r]
    tokens = {}
    for r in done:
        for call in r.get("calls", []):
            m = tokens.setdefault(call.get("model") or "unknown", {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                                   "reasoning_tokens": 0, "calls_without_usage": 0})
            m["calls"] += 1
            usage = call.get("usage") or {}
            if "prompt_tokens" not in usage or "completion_tokens" not in usage:
                m["calls_without_usage"] += 1
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                m[k] += usage.get(k, 0)
    cited = sum(len(r.get("citations", [])) for r in done)
    visual = [r["visual_correct"] for r in done if r.get("visual_correct") is not None]
    retrieval_seconds = [r["seconds"] for r in done if r["kind"] == "retrieval" and "seconds" in r]
    shown_fractions = [r["selected_gold_fraction"] for r in done if r.get("selected_gold_fraction") is not None]
    cited_fractions = [r["gold_cited_fraction"] for r in done if r.get("gold_cited_fraction") is not None]
    return {"version": VERSION, "expected": len(expected_ids) if expected_ids is not None else len(rows),
            "recorded": len(rows), "complete_run": set(expected_ids) == {r["id"] for r in rows} if expected_ids is not None else None,
            "completed": len(done), "skipped": len(rows) - len(done), "auto_pass": sum(bool(r.get("auto_pass")) for r in done),
            "by_category": buckets, "statuses": dict(status), "retrieval_n": len(retrieved),
            "retrieval_means": {k: sum(m[k] for m in retrieved) / len(retrieved) for k in retrieved[0]} if retrieved else None,
            "citation_structural_validity": sum(r.get("valid_citations", 0) for r in done) / cited if cited else None,
            "citation_count": cited, "visual_match_correct": sum(visual), "visual_match_n": len(visual),
            "latency_median_s": median(seconds) if seconds else None, "latency_p95_s": percentile95(seconds),
            "simple_latency_p95_s": percentile95(simple), "simple_latency_n": len(simple),
            "wall_latency_p95_s": percentile95(wall), "simple_wall_latency_p95_s": percentile95(simple_wall),
            "benchmark_quota_wait_s": round(sum(r.get("quota_wait_s", 0) for r in done), 4),
            "api_attempts": sum(len(r.get("api_attempts", [])) for r in done),
            "retrieval_latency_median_s": median(retrieval_seconds) if retrieval_seconds else None,
            "retrieval_latency_p95_s": percentile95(retrieval_seconds),
            "mean_selected_gold_fraction": sum(shown_fractions)/len(shown_fractions) if shown_fractions else None,
            "mean_gold_cited_fraction": sum(cited_fractions)/len(cited_fractions) if cited_fractions else None,
            "model_usage": tokens, "semantic_accuracy": None, "semantic_citation_support": None,
            "note": "Automatic proxies only; human review required. Reasoning tokens are included in completion tokens, not additive."}


def image_variant(spec, figures):
    """Reproducible synthetic query images; no caption text is added."""
    from PIL import Image, ImageDraw
    variant = spec["variant"]
    if variant in ("blank", "synthetic_shapes"):
        img = Image.new("RGB", (640, 420), "white")
        if variant == "synthetic_shapes":
            draw = ImageDraw.Draw(img)
            draw.ellipse((55, 45, 260, 250), fill="#c21d43")
            draw.polygon([(340, 310), (470, 60), (590, 320)], fill="#263acf")
    else:
        path = figures[(spec["document_id"], spec["element_id"])]
        with Image.open(path) as original:
            img = original.convert("RGB")
        if variant == "small_jpeg":
            img.thumbnail((420, 420), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=58)
            return buf.getvalue()
        if variant == "rotated_crop":
            w, h = img.size
            img = img.crop((round(w * .06), round(h * .05), round(w * .94), round(h * .95)))
            img = img.rotate(4, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
        elif variant != "original":
            raise ValueError("unknown image variant")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def rows_from(path):
    if not path.exists():
        return []
    # A corrupt/partial last line must be fixed explicitly, not silently skipped.
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate completed case in checkpoint")
    return rows


def initialize_run(directory, config, resume):
    """Require identical corpus/code/settings and scenario selection on resume."""
    directory = Path(directory)
    header = directory / "run.json"
    if resume:
        if not header.exists() or json.loads(header.read_text(encoding="utf-8")) != config:
            raise ValueError("resume refused: run configuration or fingerprint differs")
        rows = rows_from(directory / "rows.jsonl")
        if not {r["id"] for r in rows} <= set(config["case_ids"]):
            raise ValueError("checkpoint has unexpected IDs")
        return rows
    directory.mkdir(parents=True, exist_ok=False)
    header.write_bytes(canonical(config) + b"\n")
    return []


def write_summary(directory, rows, ids):
    summary = summarize(rows, ids)
    path = Path(directory) / "summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_bytes(canonical(summary) + b"\n")
    temp.replace(path)
    return summary


def export_review(directory):
    """JSONL template avoids spreadsheet formula execution and preserves multiline evidence."""
    directory = Path(directory)
    out = directory / "human_review.jsonl"
    rows = rows_from(directory / "rows.jsonl")
    with out.open("x", encoding="utf-8") as f:
        for r in rows:
            if r["kind"] != "graph" or r.get("skipped"):
                continue
            review = {"id": r["id"], "row_sha256": digest(canonical(r)), "question": r["question"],
                      "status": r["status"], "expected_status": r.get("expected_status", []), "category": r["category"],
                      "answer": r.get("answer", ""), "uncertainties": r.get("uncertainties", []), "gold_facts": r.get("gold_facts", []),
                      "citations": r.get("citations", []), "cited_evidence": r.get("cited_evidence", []),
                      "correct": None, "complete": None, "faithful": None, "supported_citations": None, "notes": ""}
            f.write(json.dumps(review, ensure_ascii=False) + "\n")
    return out


def score_review(directory):
    directory = Path(directory)
    graph = {r["id"]: r for r in rows_from(directory / "rows.jsonl") if r["kind"] == "graph" and not r.get("skipped")}
    review = rows_from(directory / "human_review.jsonl")
    totals = {"reviewed": 0, "correct": 0, "complete": 0, "faithful": 0, "supported_citations": 0, "citations": 0}
    for r in review:
        original = graph.get(r["id"])
        if original is None or digest(canonical(original)) != r["row_sha256"]:
            raise ValueError("human review refers to a different result")
        if any(r.get(k) != original.get(k, default) for k, default in (
                ("question", ""), ("status", ""), ("expected_status", []), ("category", ""),
                ("answer", ""), ("uncertainties", []), ("gold_facts", []), ("citations", []), ("cited_evidence", []))):
            raise ValueError("immutable human review material was edited")
        fields = [r.get(k) for k in ("correct", "complete", "faithful", "supported_citations")]
        if all(v is None for v in fields):
            continue
        if any(type(v) is not bool for v in fields[:3]) or type(fields[3]) is not int or not 0 <= fields[3] <= len(original.get("citations", [])):
            raise ValueError(f"{r['id']}: finish all review fields with booleans and a citation count")
        totals["reviewed"] += 1
        for k in ("correct", "complete", "faithful", "supported_citations"):
            totals[k] += r[k]
        totals["citations"] += len(original.get("citations", []))
    n, c = totals["reviewed"], totals["citations"]
    return {**totals, "eligible": len(graph), "review_complete": n == len(graph),
            "correct_rate": totals["correct"] / n if n else None,
            "complete_rate": totals["complete"] / n if n else None,
            "faithful_rate": totals["faithful"] / n if n else None,
            "semantic_citation_support": totals["supported_citations"] / c if c else None}
