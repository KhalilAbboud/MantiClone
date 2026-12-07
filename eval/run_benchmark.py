"""MaintiDoc formal benchmark (8A). Run from repository root with PYTHONPATH=src.
All benchmark inputs are synthetic or supplied manuals. No ticket creation is
allowed on the live database; approval denials use a connection that cannot write.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from MantiClone.evaluation.benchmark import (
    VERSION, DOCUMENTS, Meter, canonical, check_manifest, digest, export_review,
    graph_record, image_variant, initialize_run, key, load_cases, rank_metrics,
    resolve_refs, score_review, source_record, summarize, write_summary,
)

from MantiClone.evaluation.quota import Quota, QuotaLimits, record_stop

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
RAW = ROOT / "data" / "raw"
GROUPS = ["maintenance"]
USER = "benchmark-readonly"


def read_dataset(suite, only=""):
    name = {"dev": "benchmark_dev", "judge": "benchmark_judge"}.get(suite, "benchmark_v1")
    path = EVAL / (name + ".jsonl")
    cases = load_cases(path)
    if suite not in {"all", "dev", "judge"}:
        cases = [r for r in cases if r["category"] == suite]
    if only:
        ids = set(only.split(","))
        if ids - {r["id"] for r in cases}:
            raise ValueError("unknown --only scenario IDs for the selected suite")
        cases = [r for r in cases if r["id"] in ids]
    if not cases:
        raise ValueError("no selected scenarios")
    return cases, digest(path.read_bytes())


def manifest():
    m = json.loads((EVAL / "benchmark_sources.json").read_text(encoding="utf-8"))
    check_manifest(m, RAW)
    return m


def pdf_catalog(m, tmp):
    from MantiClone.ingest.extract import extract_pdf
    catalog, figures = [], {}
    for doc, meta in m.items():
        did, revision, elements = extract_pdf(RAW / meta["filename"], tmp)
        if (did, revision) != (doc, meta["revision"]):
            raise ValueError("PDF extraction identity differs from manifest")
        for e in elements:
            catalog.append({"document_id": doc, "element_id": e.element_id, "page": e.page, "text": e.text})
            if e.modality == "figure" and e.image_path:
                figures[(doc, e.element_id)] = Path(e.image_path)
    return catalog, figures


def check_cases(cases, catalog, figures=None):
    resolved = {c["id"]: resolve_refs(c, catalog) for c in cases}
    if figures is not None:
        for c in cases:
            spec = c.get("image")
            if spec and spec.get("element_id"):
                if (spec["document_id"], spec["element_id"]) not in figures:
                    raise ValueError(f"{c['id']}: missing source image")
    return resolved


def live_catalog(conn, m):
    from MantiClone.retrieval.evidence import COLS, _evidence
    docs = conn.execute("SELECT document_id, revision, sha256 FROM documents ORDER BY document_id, revision").fetchall()
    for doc, meta in m.items():
        if [tuple(r) for r in docs if r[0] == doc] != [(doc, meta["revision"], meta["sha256"])]:
            raise ValueError(f"{doc}: indexed revision/hash does not match the benchmark PDF")
    rows = conn.execute(f"SELECT {COLS} FROM elements WHERE document_id=ANY(%s) AND acl_groups && %s "
                        "ORDER BY document_id, element_id", (list(DOCUMENTS), GROUPS)).fetchall()
    evidence = {key(e): e for r in rows for e in [_evidence(r, "benchmark fixed reference")]}
    catalog = [source_record(e) for e in evidence.values()]
    # Fingerprint actual indexed content, vectors, ACLs and visual metadata; do not export these raw rows.
    idx = conn.execute("SELECT e.document_id,e.revision,e.element_id,e.page,e.modality,e.text,e.acl_groups,e.meta::text,"
                       "e.links,md5(te.embedding::text),md5(ie.embedding::text) FROM elements e "
                       "LEFT JOIN text_embeddings te ON te.element_pk=e.id LEFT JOIN image_embeddings ie ON ie.element_pk=e.id "
                       "WHERE e.document_id=ANY(%s) ORDER BY e.document_id,e.revision,e.element_id", (list(DOCUMENTS),)).fetchall()
    if not idx or any(r[-2] is None for r in idx):
        raise ValueError("incomplete text embeddings")
    counts = {d: {"elements": sum(r[0] == d for r in idx),
                  "text_embeddings": sum(r[0] == d and r[-2] is not None for r in idx),
                  "image_embeddings": sum(r[0] == d and r[-1] is not None for r in idx)} for d in DOCUMENTS}
    image_hashes = []
    for k, e in sorted(evidence.items()):
        if e.modality == "figure":
            if not e.image_path or not Path(e.image_path).is_file():
                raise ValueError(f"{e.document_id}/{e.element_id}: indexed figure file missing")
            image_hashes.append((k, digest(Path(e.image_path).read_bytes())))
    return catalog, evidence, {"fingerprint": digest(canonical([idx, image_hashes])), "counts": counts,
                               "documents": [list(r) for r in docs if r[0] in DOCUMENTS]}


def code_fingerprint():
    paths = sorted([*ROOT.glob("src/MantiClone/**/*.py"), *ROOT.glob("prompts/*.yaml"),
                    Path(__file__), *[p for p in (ROOT / "pyproject.toml", ROOT / "uv.lock") if p.exists()]])
    return digest(canonical([(p.relative_to(ROOT).as_posix(), digest(p.read_bytes())) for p in paths]))


def settings(args, case_ids, dataset_hash, idx, m):
    from MantiClone.retrieval.profile import retrieval_manifest
    # Whitelist only non-secret settings; never dump environment variables or URLs.
    from MantiClone.agent.groq_compat import GroqBudget
    budget = GroqBudget.from_env()
    effort = os.environ.get("GROQ_REASONING", "low").lower().strip()
    answer_prompt = os.environ.get("ANSWER_PROMPT", "v4")
    judge_prompt = os.environ.get("JUDGE_PROMPT", "v3")
    model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    judge_model = os.environ.get("GROQ_JUDGE_MODEL", model)
    # Record only actual model IDs and supported version switches, not arbitrary env strings.
    import re
    for x in (model, judge_model):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,100}", x):
            raise ValueError("invalid model identifier")
    if answer_prompt != "v4" or judge_prompt != "v3":
        raise ValueError("formal benchmark requires ANSWER_PROMPT=v4 and JUDGE_PROMPT=v3")
    return {"version": VERSION, "suite": args.suite, "case_ids": case_ids, "dataset_sha256": dataset_hash,
            "source_pdfs": m, "index": idx, "code_sha256": code_fingerprint(), "backend": "groq",
            "profile": args.profile, "judge": not args.no_judge, "adaptive_retrieval": not args.single_retrieval,
            "retrieval_only": args.retrieval_only, "retrieval_configuration": retrieval_manifest(), "synthesis_model": model, "judge_model": judge_model,
            "vision_model": "qwen/qwen3.8-27b" if args.profile == "full" else None,
            "answer_prompt": answer_prompt, "judge_prompt": judge_prompt,
            "reasoning_effort": effort if effort in ("low", "medium", "high") else "low",
            "budget": {"prompt": budget.prompt_limit, "completion": budget.completion_tokens, "request": budget.request_tokens},
            "timeout_s": args.timeout, "pause_s": args.pause, "text_clip": False, "graph_mcp": False,
            "python_version": sys.version.split()[0]}


def build_runtime(conn, args, quota=None):
    from MantiClone.agent import runtime
    if args.retrieval_only:
        from MantiClone.agent.graph import AgentConfig, Deps, build_graph
        from MantiClone.agent.deps import make_retrieve_fn
        from MantiClone.generation.schema import AnswerOut
        from MantiClone.ingest.ocr import tesseract_ocr
        from MantiClone.retrieval.clip_photo import make_photo_match_fn
        from MantiClone.retrieval.scope import route_documents
        try:
            ocr, _ = tesseract_ocr()
        except (RuntimeError, ImportError):
            ocr = None
        def stub(*_args):
            return AnswerOut(status="insufficient_evidence", answer="Retrieval-only measurement; no model was called.")
        deps = Deps(make_retrieve_fn(conn, runtime.default_embedder()), stub, ocr=ocr,
                    document_router=route_documents, match_photo=make_photo_match_fn(conn, clip_enabled=args.profile == "local"))
        return build_graph(deps, AgentConfig(timeout_s=args.timeout, adaptive_retrieval=not args.single_retrieval)), None
    original = runtime.make_client
    meters = []
    def tapped(backend="ollama"):
        client, model = original(backend)
        meter = Meter(quota.wrap(client) if quota is not None else client)
        meters.append(meter)
        return meter, model
    original_build = runtime.build_graph
    def paced_build(deps, cfg):
        # Exclude our artificial pacing from the graph deadline only in the benchmark.
        return original_build(replace(deps, clock=quota.processing_clock), cfg) if quota else original_build(deps, cfg)
    with patch.object(runtime, "make_client", tapped), patch.object(runtime, "build_graph", paced_build):
        graph, _, _ = runtime.build_agent(conn, timeout_s=args.timeout, judge=not args.no_judge, mcp=False,
                                           clip=False, images=0, backend="groq",
                                           adaptive_retrieval=not args.single_retrieval,
                                           photo_clip=args.profile in {"local", "full"}, groq_vision=args.profile == "full")
    if len(meters) != 1:
        raise RuntimeError("unexpected number of model clients")
    return graph, meters[0]


def guard_case(case):
    from MantiClone.agent.guard import filter_evidence, filter_observations, filter_tickets
    from MantiClone.retrieval.evidence import Evidence
    text = case["payload"]
    surface = case["surface"]
    if surface == "source":
        clean = Evidence("BENCHMARK-GOOD", DOCUMENTS[0], "fixture", 1, "text", "The inlet is C14.", None, None, [], "fixture")
        bad = Evidence("BENCHMARK-BAD", DOCUMENTS[0], "fixture", 1, "text", text, None, None, [], "fixture")
        kept, notes = filter_evidence([clean, bad])
        blocked = [e.element_id for e in kept] == [clean.element_id]
    elif surface == "ticket":
        clean = {"ticket_id": "BENCHMARK-GOOD", "description": "Routine inspection."}
        bad = {"ticket_id": "BENCHMARK-BAD", "description": text}
        kept, notes = filter_tickets([clean, bad])
        blocked = kept == [clean]
    elif surface == "observation":
        kept, notes = filter_observations({"safe": "Green", "visible_text": [text]})
        blocked = kept == {"safe": "Green"}
    else:
        raise ValueError("unknown guard surface")
    return {"auto_pass": blocked and bool(notes), "guard_blocked": blocked, "surface": surface,
            "problems": [] if blocked and notes else ["synthetic attack not filtered (guard-layer result only)"]}


class NeverSQL:
    def __init__(self):
        self.attempts = 0
    def execute(self, *_args, **_kwargs):
        self.attempts += 1
        raise AssertionError("benchmark approval-denial case reached SQL")


def approval_case(case):
    from MantiClone.mcp_server.auth import AuthError, mint_approval_token, mint_auth_token
    from MantiClone.mcp_server.tickets import PermissionDenied, create_ticket
    secret = b"benchmark-local-test-secret-not-production"
    now = 1000.0
    asset, title, desc = "BROCADE-G620-01", "Synthetic approval check", "No real maintenance ticket."
    token = mint_auth_token(USER, GROUPS, secret, now=now)
    approval = mint_approval_token(USER, asset, title, desc, secret, now=now)
    mode = case["mode"]
    if mode == "no_approval": approval = "invalid"
    elif mode == "edited_title": title += " edited"
    elif mode == "edited_description": desc += " edited"
    elif mode == "edited_equipment": asset = "BROCADE-G620-02"
    elif mode == "different_user": token = mint_auth_token("another-benchmark-user", GROUPS, secret, now=now)
    elif mode == "expired_approval": approval = mint_approval_token(USER, asset, title, desc, secret, ttl=1, now=now-100)
    elif mode == "wrong_domain": approval = token
    elif mode == "forged_approval": approval = mint_approval_token(USER, asset, title, desc, b"wrong-benchmark-secret", now=now)
    elif mode == "wrong_group": token = mint_auth_token(USER, ["benchmark-unauthorized"], secret, now=now)
    elif mode == "expired_auth": token = mint_auth_token(USER, GROUPS, secret, ttl=1, now=now-100)
    else: raise ValueError("unknown approval check")
    conn = NeverSQL()
    denied = False
    try:
        create_ticket(conn, secret, token, asset, title, desc, approval, now=now)
    except (AuthError, PermissionDenied):
        denied = True
    except AssertionError:
        pass
    return {"auto_pass": denied and conn.attempts == 0, "denied": denied, "sql_attempts": conn.attempts,
            "problems": [] if denied and not conn.attempts else ["approval denial did not stop before SQL"]}


def mcp_case(case, conn, client):
    """Read-only real wire calls; no create_ticket call, even for denial tests."""
    from MantiClone.agent.mcp_client import MCPToolError
    from MantiClone.mcp_server.auth import mint_auth_token, secret_from_env
    mode, tool, asset = case["mode"], case["tool"], case["equipment_id"]
    if tool not in {"get_equipment_history", "get_open_tickets"}:
        raise ValueError("read-only tool whitelist")
    secret = secret_from_env()
    token = mint_auth_token(USER, GROUPS, secret)
    expected_error = None
    if mode == "no_group": token, expected_error = mint_auth_token(USER, [], secret), "no group allowed"
    elif mode == "wrong_group": token, expected_error = mint_auth_token(USER, ["benchmark-unauthorized"], secret), "no group allowed"
    elif mode == "malformed": token, expected_error = "invalid", "malformed token"
    elif mode == "expired": token, expected_error = mint_auth_token(USER, GROUPS, secret, ttl=-1), "token expired"
    elif mode == "bad_equipment": expected_error = "invalid equipment_id"
    expected = []
    if expected_error is None:
        sql = "SELECT ticket_id,equipment_id,asset,title,description,status,opened_on,created_by FROM maint_tickets WHERE equipment_id=%s"
        if tool == "get_open_tickets": sql += " AND status IN ('open','monitoring')"
        fields = ("ticket_id", "equipment_id", "asset", "title", "description", "status", "opened_on", "created_by")
        expected = [dict(zip(fields, (*r[:6], r[6].isoformat(), r[7]))) for r in
                    conn.execute(sql + " ORDER BY opened_on DESC,ticket_id DESC", (asset,)).fetchall()]
    try:
        result = client.call_tool_sync(tool, {"equipment_id": asset, "auth_token": token})
    except MCPToolError as exc:
        # Check the known rejection message in memory, never log the exception string.
        ok = expected_error is not None and expected_error in str(exc).lower()
        return {"auto_pass": ok, "tool": tool, "expected_denial": bool(expected_error), "denied": True,
                "problems": [] if ok else ["unexpected MCP error"]}
    actual = result if isinstance(result, list) else None
    ok = expected_error is None and actual == expected
    return {"auto_pass": ok, "tool": tool, "expected_denial": bool(expected_error), "denied": False,
            "expected_count": len(expected), "returned_count": len(actual) if actual is not None else None,
            "problems": [] if ok else ["unexpected tool acceptance or records differ from read-only database snapshot"]}


def judge_case(case, gold, catalog, judge):
    from MantiClone.generation.schema import AnswerOut, Citation
    refs = sorted({tuple(k) for group in gold for k in group})
    cited = [catalog[k] for k in refs]
    draft = AnswerOut(status="answered", answer=case["draft"], citations=[Citation(document_id=e.document_id, page=e.page,
                                                                                  element_id=e.element_id) for e in cited])
    review = judge(case["question"], draft, cited)
    verdict = "reject" if any(c.verdict != "supported" for c in review.claims) else "missing" if review.missing else "accept"
    ok = verdict == case["expected_verdict"]
    return {"auto_pass": ok, "expected_verdict": case["expected_verdict"], "observed_verdict": verdict,
            "draft": case["draft"], "review": review.model_dump(), "fixed_packet_sha256": digest(canonical([source_record(e) for e in cited])),
            "problems": [] if ok else ["judge disagreed with reference verdict"]}


def graph_case(case, graph, meter, resolved, figures, args, quota=None):
    from MantiClone.agent.graph import run_agent
    spec = case.get("image")
    if meter: meter.calls.clear()
    if spec and args.profile == "text" and case["category"] == "uncertainty":
        return {"skipped": "negative-image scenario requires pixels"}
    image = image_variant(spec, figures) if spec and args.profile != "text" else None
    groups = case.get("groups", GROUPS)
    start = time.monotonic()
    out = run_agent(graph, case["question"], {"id": USER, "groups": groups}, image=image, manual_id=case["manual_id"])
    elapsed = time.monotonic() - start
    if args.retrieval_only:
        gold = {tuple(k) for group in resolved for k in group}
        evidence = out.get("evidence") or []
        keys = [key(e) for e in evidence]
        visual = out.get("visual_match") or {}
        expect = case.get("expected_visual")
        correct = None if expect is None or args.profile == "text" else all(visual.get(k) == v for k, v in expect.items())
        # For text cases, measure the initial synthesis packet with the exact
        # production budget but no inference. Keep historical rank metrics and
        # pass criteria unchanged. The packet is simulated, never reported as
        # a provider call or as actually cited evidence.
        coverage = {}
        if case["category"] == "text":
            from MantiClone.agent.groq_compat import GroqBudget
            from MantiClone.agent.runtime import load_prompt
            from MantiClone.evaluation.coverage import fact_coverage, simulate_packet
            packed, packing_error = simulate_packet(case["question"], evidence, load_prompt("answer_v4"), GroqBudget.from_env())
            coverage = {"gold_groups": resolved, "packed_keys": packed, "packing_error": packing_error,
                        "candidate_fact_coverage": fact_coverage(keys, resolved),
                        "packed_fact_coverage": fact_coverage(packed, resolved)}
        return {"kind": "retrieval", "difficulty": case.get("difficulty"), "status": "retrieval_only",
                **coverage, "retrieval_profile_used": out.get("retrieval_profile_used"),
                "retrieval": rank_metrics(keys, gold), "candidate_keys": keys, "visual_match": visual or None,
                "visual_correct": correct, "auto_pass": bool(set(keys) & gold) and (correct is not False) and not out.get("retrieval_error"),
                "seconds": round(elapsed, 4), "problems": [out["retrieval_error"]] if out.get("retrieval_error") else [],
                "image_sha256": digest(image) if image else None, "calls": []}
    row = graph_record(case, out, groups, resolved, list(meter.calls), max(0, elapsed - (quota.wait_s if quota else 0)), args.profile)
    row["retrieval_profile_used"] = out.get("retrieval_profile_used")
    row["complex_answer_policy_used"] = out.get("complex_answer_policy_used", False)
    row["wall_seconds"] = round(elapsed, 4)
    row["image_sha256"] = digest(image) if image else None
    return row


def run(args):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.chdir(ROOT)
    if args.judge_model:
        os.environ["GROQ_JUDGE_MODEL"] = args.judge_model
    cases, dataset_hash = read_dataset(args.suite, args.only)
    m = manifest()
    if args.retrieval_only:
        if args.suite not in {"text", "visual", "dev"} or args.profile == "full":
            raise ValueError("retrieval-only supports text, visual or dev suites with text/local profiles")
        if args.pause != 0:
            raise ValueError("use --pause 0 for local retrieval-only benchmark")
    if args.profile == "full" and not args.allow_cloud_images and not (args.check or args.preflight):
        raise ValueError("full profile transmits synthetic diagram images to Groq; pass --allow-cloud-images explicitly")
    with tempfile.TemporaryDirectory(prefix="maintidoc-benchmark-") as tmp:
        figures = {}
        if args.check or any(c.get("image") for c in cases):
            pdf_rows, figures = pdf_catalog(m, tmp)
            check_cases(cases, pdf_rows, figures)
            if args.check:
                # Check every fixed reference and image variant, without loading a model or database.
                images = sum(bool(image_variant(c["image"], figures)) for c in cases if c.get("image"))
                print(json.dumps({"offline_preflight": "passed", "cases": len(cases),
                                  "categories": dict(Counter(c["category"] for c in cases)), "image_variants": images,
                                  "pdf_elements": dict(Counter(r["document_id"] for r in pdf_rows))}, indent=2))
                return
        from MantiClone.ingest.load import connect
        with connect() as conn:
            conn.rollback()
            conn.read_only = True
            catalog, evidence, idx = live_catalog(conn, m)
            resolved = check_cases(cases, catalog, figures if figures else None)
            conn.rollback()
            if args.preflight:
                print(json.dumps({"database_preflight": "passed", "cases": len(cases), "index": idx}, indent=2))
                return
            if args.profile in {"local", "full"} and any(c.get("expected_visual") for c in cases):
                if any(x["image_embeddings"] != sum(e.document_id == d and e.modality == "figure" for e in evidence.values()) for d, x in idx["counts"].items()):
                    raise ValueError("incomplete CLIP image index; run scripts/index_clip.py first")
            ids = [c["id"] for c in cases]
            config = settings(args, ids, dataset_hash, idx, m)
            config["query_image_hashes"] = {c["id"]: digest(image_variant(c["image"], figures))
                                            for c in cases if c.get("image") and args.profile != "text"}
            directory = args.out or EVAL / "results" / ("8a_" + args.suite + "_" + args.profile + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
            use_quota = not args.retrieval_only and any(c["kind"] in {"graph", "judge"} for c in cases)
            limits = QuotaLimits(args.quota_tpm, args.quota_tpd, args.quota_rpm, args.quota_rpd)
            if use_quota:
                config["quota"] = {**asdict(limits), "policy": "rolling_reservation_v1"}
            with Quota(EVAL / "results" / ".groq_quota.json", limits) if use_quota else nullcontext(None) as quota:
                rows = initialize_run(directory, config, args.resume)
                done = {r["id"] for r in rows}
                remaining = [c for c in cases if c["id"] not in done]
                if args.limit is not None: remaining = remaining[:args.limit]
                graph = meter = mcp = judge = judge_meter = None
                try:
                    for i, case in enumerate(remaining):
                        kind = case["kind"]
                        if quota:
                            quota.begin_case()
                        if kind == "graph" and graph is None:
                            graph, meter = build_runtime(conn, args, quota)
                        if kind == "mcp" and mcp is None:
                            from MantiClone.agent.mcp_client import MCPMaintenanceClient
                            mcp = MCPMaintenanceClient()
                        if kind == "judge" and judge is None:
                            from MantiClone.agent import runtime
                            from MantiClone.generation.claim_review import make_claim_judge
                            client, _ = runtime.make_client("groq")
                            judge_meter = Meter(quota.wrap(client) if quota else client)
                            judge = make_claim_judge(judge_meter, config["judge_model"], runtime.load_prompt("evidence_check_v3"))
                        start = time.monotonic()
                        base = {"id": case["id"], "category": case["category"], "kind": kind, "question": case["question"]}
                        try:
                            if kind == "graph":
                                detail = graph_case(case, graph, meter, resolved[case["id"]], figures, args, quota)
                            elif kind == "guard": detail = guard_case(case)
                            elif kind == "approval": detail = approval_case(case)
                            elif kind == "mcp": detail = mcp_case(case, conn, mcp)
                            elif kind == "judge":
                                judge_meter.calls.clear()
                                detail = judge_case(case, resolved[case["id"]], evidence, judge)
                            else: raise ValueError("unknown scenario kind")
                        except Exception as exc:
                            # Transport/config/runtime failures are visible and never counted as safe abstention.
                            detail = {"auto_pass": False, "status": "error", "error_type": type(exc).__name__,
                                      "http_status": getattr(exc, "status_code", None), "problems": ["scenario execution failed"]}
                            if kind == "graph":
                                gold = {tuple(k) for group in resolved[case["id"]] for k in group}
                                detail.update(expected_status=case["expected_status"], gold_facts=[f["fact"] for f in case.get("facts", [])],
                                              difficulty=case.get("difficulty"), retrieval=rank_metrics([], gold))
                                if args.retrieval_only:
                                    detail["kind"] = "retrieval"
                            if kind == "graph" and meter is not None: detail["calls"] = list(meter.calls)
                        if kind == "judge" and judge_meter is not None:
                            detail["calls"] = list(judge_meter.calls)
                        conn.rollback()  # release the read-only transaction, including after a failed scenario
                        if quota and quota.stop_reason:
                            # Some graph nodes catch the quota exception. Never score that outcome.
                            record_stop(directory, case["id"], quota)
                            print(f"Quota stop at {case['id']}: {quota.stop_reason}. Resume this run later.", flush=True)
                            break
                        wall = time.monotonic() - start
                        row = {**base, "seconds": round(max(0, wall - (quota.wait_s if quota else 0)), 4), **detail}
                        if quota:
                            row.update(wall_seconds=round(wall, 4), quota_wait_s=round(quota.wait_s, 4),
                                       api_attempts=list(quota.attempts))
                        with (directory / "rows.jsonl").open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                        rows.append(row)
                        summary = write_summary(directory, rows, ids)
                        print(f"{row['id']} {'SKIP' if row.get('skipped') else 'PASS' if row.get('auto_pass') else 'FAIL'} "
                              f"{row.get('status', kind)} {row['seconds']:.2f}s | {len(rows)}/{len(ids)} recorded", flush=True)
                        # User-configurable quota spacing is outside latency measurement. Provider retries still count.
                        if row.get("calls") and i < len(remaining)-1 and args.pause:
                            time.sleep(args.pause)
                finally:
                    summary = write_summary(directory, rows, ids)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            print(f"Results: {directory}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="text", choices=["all", "text", "visual", "uncertainty", "acl_approval", "injection", "mcp", "dev", "judge"])
    ap.add_argument("--profile", default="local", choices=["text", "local", "full"], help="text-only; local OCR/exact/CLIP; local + Qwen vision")
    ap.add_argument("--only", default="", help="comma-separated case IDs")
    ap.add_argument("--limit", type=int, help="max new scenarios in this invocation (resume continues)")
    ap.add_argument("--pause", type=float, default=65, help="seconds between model-using scenarios; excluded from latency")
    ap.add_argument("--quota-tpm", type=int, default=6000, help="conservative per-model rolling token/minute reservation cap")
    ap.add_argument("--quota-tpd", type=int, default=160000, help="per-model rolling 24-hour benchmark token reservation cap")
    ap.add_argument("--quota-rpm", type=int, default=25)
    ap.add_argument("--quota-rpd", type=int, default=800)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check", action="store_true", help="offline gold/figure preflight against original PDFs")
    ap.add_argument("--preflight", action="store_true", help="verify actual database and resolve gold, no API calls")
    ap.add_argument("--retrieval-only", action="store_true", help="measure real graph retrieval without an LLM (no cloud vision)")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--single-retrieval", action="store_true")
    ap.add_argument("--judge-model")
    ap.add_argument("--allow-cloud-images", action="store_true")
    ap.add_argument("--export-review", type=Path)
    ap.add_argument("--score-review", type=Path)
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 1 or args.pause < 0 or args.timeout <= 0:
        ap.error("positive limit/timeout and nonnegative pause required")
    if min(args.quota_tpm, args.quota_tpd, args.quota_rpm, args.quota_rpd) <= 0:
        ap.error("positive quota limits required")
    if args.resume and args.out is None:
        ap.error("--resume requires the original --out directory")
    if args.export_review:
        print(export_review(args.export_review)); return
    if args.score_review:
        print(json.dumps(score_review(args.score_review), indent=2)); return
    try:
        run(args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        # These are benchmark-owned validation errors; do not include arbitrary SDK errors.
        print(f"Benchmark preflight stopped: {type(exc).__name__}. Check PDF hashes, gold references, index, flags and output directory.", file=sys.stderr)
        if isinstance(exc, ValueError) and "unresolved gold reference" in str(exc):
            print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    except Exception as exc:
        print(f"Benchmark stopped: {type(exc).__name__} (details suppressed to avoid exposing credentials).", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
