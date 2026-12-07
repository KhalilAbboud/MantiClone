"""Independent OpenRouter 8A benchmark. Reuses the frozen Groq dataset and scorers.
No edits to the original runner, source package, prompts, or dependency lock.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openrouter_provider import backend as op
from openrouter_provider.quota import OpenRouterQuota, LIMITS, POLICY, IMAGE_QUOTA_ESTIMATE
import run_benchmark as base
from run_benchmark import (EVAL, read_dataset, manifest, pdf_catalog, check_cases, live_catalog,
                           graph_case, guard_case, approval_case, mcp_case, judge_case)
from MantiClone.evaluation.benchmark import (VERSION, Meter, canonical, digest, export_review, image_variant,
    initialize_run, rank_metrics, score_review, write_summary)
from MantiClone.evaluation.quota import record_stop


def settings(args, case_ids, dataset_hash, idx, m):
    from MantiClone.retrieval.profile import retrieval_manifest
    c = op.OpenRouterSettings.from_env(judge_model=args.judge_model)
    b = c.budget
    extension = sorted([*ROOT.glob("openrouter_provider/*.py"), Path(__file__)])
    code = digest(canonical([base.code_fingerprint(), [(p.relative_to(ROOT).as_posix(), digest(p.read_bytes())) for p in extension]]))
    return {"version": VERSION, "suite": args.suite, "case_ids": case_ids, "dataset_sha256": dataset_hash,
            "source_pdfs": m, "index": idx, "code_sha256": code, "backend": "openrouter",
            "profile": args.profile, "judge": not args.no_judge, "adaptive_retrieval": not args.single_retrieval,
            "retrieval_only": args.retrieval_only, "retrieval_configuration": retrieval_manifest(), "synthesis_model": c.model, "judge_model": c.judge_model,
            "vision_model": c.vision_model if args.profile == "full" else None,
            "answer_prompt": "v4", "judge_prompt": "v3",
            "reasoning_effort": {"synthesis": c.synthesis_thinking, "judge": c.judge_thinking, "vision": "low"},
            "provider_policy": op.routing_policy(),
            "schema_mode": op.SCHEMA_MODE, "request_timeout_s": {"text": op.TEXT_TIMEOUT, "vision": op.VISION_TIMEOUT},
            "budget": {"prompt": b.prompt_limit, "completion": b.completion_tokens, "request": b.request_tokens},
            "quota": {"policy": POLICY, "requests_per_minute": LIMITS.rpm, "requests_per_24h": LIMITS.rpd,
                      "image_token_estimate": IMAGE_QUOTA_ESTIMATE},
            "timeout_s": args.timeout, "pause_s": args.pause, "text_clip": False, "graph_mcp": False,
            "python_version": sys.version.split()[0]}


def build_runtime(conn, args, quota=None):
    if args.retrieval_only:
        return base.build_runtime(conn, args)
    settings = op.OpenRouterSettings.from_env(judge_model=args.judge_model)
    client, _ = op.make_client(settings)
    meter = Meter(quota.wrap(client) if quota else client)
    graph, _, _ = op.build_agent(conn, args.timeout, judge=not args.no_judge, mcp=False, clip=False,
                                 adaptive_retrieval=not args.single_retrieval,
                                 photo_clip=args.profile in {"local", "full"}, cloud_vision=args.profile == "full",
                                 settings=settings, client=meter, clock=quota.processing_clock if quota else None)
    return graph, meter


def run(args):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.chdir(ROOT)
    cases, dataset_hash = read_dataset(args.suite, args.only)
    m = manifest()
    if args.retrieval_only:
        if args.suite not in {"text", "visual", "dev"} or args.profile == "full":
            raise ValueError("retrieval-only supports text, visual or dev suites with text/local profiles")
        if args.pause != 0:
            raise ValueError("use --pause 0 for local retrieval-only benchmark")
    if args.profile == "full" and not args.allow_cloud_images and not (args.check or args.preflight):
        raise ValueError("full profile transmits synthetic diagram images to OpenRouter; pass --allow-cloud-images explicitly")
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
            directory = args.out or EVAL / "results" / ("8a6_openrouter_" + args.suite + "_" + args.profile + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
            use_quota = not args.retrieval_only and any(c["kind"] in {"graph", "judge"} for c in cases)
            with OpenRouterQuota() if use_quota else nullcontext(None) as quota:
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
                            client, _ = op.make_client(op.OpenRouterSettings.from_env(judge_model=args.judge_model))
                            judge_meter = Meter(quota.wrap(client) if quota else client)
                            judge = make_claim_judge(judge_meter, config["judge_model"], runtime.load_prompt("evidence_check_v3"))
                        start = time.monotonic()
                        row_base = {"id": case["id"], "category": case["category"], "kind": kind, "question": case["question"]}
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
                            print(f"Provider/benchmark stop at {case['id']}: {quota.stop_reason}. Resume this run later.", flush=True)
                            break
                        wall = time.monotonic() - start
                        row = {**row_base, "seconds": round(max(0, wall - (quota.wait_s if quota else 0)), 4), **detail}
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
    ap.add_argument("--profile", default="local", choices=["text", "local", "full"], help="text-only; local OCR/exact/CLIP; local + OPENROUTER vision")
    ap.add_argument("--only", default="", help="comma-separated case IDs")
    ap.add_argument("--complex-only", action="store_true", help="Select frozen Brocade B21-B30; requires text suite")
    ap.add_argument("--limit", type=int, help="max new scenarios in this invocation (resume continues)")
    ap.add_argument("--pause", type=float, default=0, help="optional seconds between model-using scenarios; quota pacing remains active")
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
    if args.complex_only:
        if args.suite != "text" or args.only:
            ap.error("--complex-only requires text suite and no --only")
        args.only = ",".join(f"B{i}" for i in range(21, 31))
    if (args.limit is not None and args.limit < 1 or not math.isfinite(args.pause)
            or args.pause < 0 or not math.isfinite(args.timeout) or args.timeout <= 0):
        ap.error("positive limit/timeout and nonnegative pause required")
    if args.resume and args.out is None:
        ap.error("--resume requires the original --out directory")
    if args.export_review:
        print(export_review(args.export_review)); return
    if args.score_review:
        print(json.dumps(score_review(args.score_review), indent=2)); return
    try:
        run(args)
    except op.OpenRouterConfigError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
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
