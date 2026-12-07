"""Why did this question get this answer? Runs one question through the whole pipeline and prints what retrieval found,
what the model was actually given, how each model call ended, and what the final status rests on.
Usage: uv run python scripts/trace_question.py "question" [--backend groq] [--equipment SAN-LAB-2000] [--no-mcp]"""
import argparse
import time
from pathlib import Path

from MantiClone.agent.graph import run_agent
from MantiClone.generation import synthesize as syn
from MantiClone.generation.schema import AnswerOut
from MantiClone.generation.claim_review import ClaimReview, UnitReview, CompactUnitReview

USER = {"id": "trace", "groups": ["maintenance"]}


class Tap:
    """Wraps a model client and keeps every call: what was sent, what came back, how long it took."""

    def __init__(self, client):
        self._client, self.calls = client, []

    def chat(self, **kw):
        t0 = time.time()
        schema = kw.get("format") or {}
        title = schema.get("title", "") if isinstance(schema, dict) else ""
        record = {"messages": [{k: v for k, v in m.items() if k != "images"} for m in (kw.get("messages") or [])], "schema": bool(schema),
                  "kind": "cloud vision" if title == "CloudPhotoObservations" else "vision" if title == "PhotoObservations" else "claim review" if title in ("ClaimReview", "UnitReview", "CompactUnitReview") else ("legacy review" if title == "JudgeOut" else "synthesis"),
                  "model": kw.get("model")}
        try:
            res = self._client.chat(**kw)
        except Exception as e:
            # Only the exception type/status, never a provider response that may include secrets.
            self.calls.append({**record, "seconds": time.time() - t0, "res": None,
                               "error": type(e).__name__, "status_code": getattr(e, "status_code", None)})
            raise
        self.calls.append({**record, "seconds": time.time() - t0, "res": res})
        return res

    def __getattr__(self, name):
        return getattr(self._client, name)


def run_trace(graph, tap: Tap, question: str, equipment: str | None = None, *, image=None, manual_id=None) -> dict:
    tap.calls.clear()
    out = run_agent(graph, question, USER, equipment_id=equipment, image=image, manual_id=manual_id)
    return {"question": question, "out": out, "calls": list(tap.calls)}


def _parse(content: str, kind="synthesis") -> str:
    try:
        if kind in ("vision", "cloud vision"):
            if kind == "cloud vision":
                from MantiClone.generation.cloud_vision import CloudPhotoObservations as ObservationSchema
            else:
                from MantiClone.generation.vision import PhotoObservations as ObservationSchema
            obs = ObservationSchema.model_validate_json(content)
            return f"OK readable={obs.readable} labels={len(obs.visible_text)}"
        if kind == "claim review":
            # Keep parsing historical claim-review traces as well as the numbered protocol.
            try:
                review = UnitReview.model_validate_json(content)
                return f"OK units={len(review.units)} missing={len(review.missing)}"
            except ValueError:
                try:
                    review = CompactUnitReview.model_validate_json(content)
                    return f"OK compact units={len(review.units)} missing={len(review.missing)}"
                except ValueError:
                    review = ClaimReview.model_validate_json(content)
                    return f"OK claims={len(review.claims)} missing={len(review.missing)}"
        if kind == "legacy review":
            from MantiClone.generation.judge import JudgeOut
            review = JudgeOut.model_validate_json(content)
            return f"OK citation verdicts={len(review.verdicts)}"
        return f"OK status={AnswerOut.model_validate_json(content or '').status}"
    except Exception as e:  # shown, not raised: this is a diagnostic
        return "INVALID " + (type(e).__name__ if kind in ("vision", "cloud vision") else " ".join(str(e).split())[:140])


def provider_label(budget):
    return {"nvidia": "NVIDIA", "cloudflare": "Cloudflare", "gemini": "Gemini", "gemma": "Gemma", "zai": "Z.ai", "openrouter": "OpenRouter"}.get(budget.get("backend"), "Groq")


def render(trace: dict) -> str:
    out, calls = trace["out"], trace["calls"]
    final = out["final"]
    evidence = out.get("evidence") or []
    packet = out.get("shown_evidence")
    synthesis_reached = "synthesize" in out["trace"]
    shown = {(e.document_id, e.element_id) for e in (syn.shown_evidence(evidence) if packet is None else packet)} if synthesis_reached else set()
    budget = out.get("context_budget")
    synthesis_calls = [c for c in calls if c.get("kind", "synthesis") == "synthesis"]
    rejected = bool(synthesis_calls and synthesis_calls[-1].get("error"))
    cut = [e for e in evidence if (e.document_id, e.element_id) not in shown]
    lines = [f"QUESTION: {trace['question']}",
             f"PATH: {' > '.join(out['trace'])} | final status: {final.status} | model calls: {len(calls)} | retries: {out.get('retries', 0)}",
             f"UNCERTAINTIES: {final.uncertainties or '-'}", f"EVIDENCE ({len(evidence)} items, {len(shown)} {'selected for rejected request' if rejected else 'shown to the model'}):"]
    if budget:
        lines.append(f"CONTEXT ({provider_label(budget)}, estimated): {budget['estimated_prompt_tokens']}/{budget['prompt_limit']} prompt tokens; "
                     f"completion reserve {budget['completion_reserve']}; request limit {budget['request_limit']}; "
                     f"headroom {budget['headroom']}")
    for i, e in enumerate(evidence, 1):
        cut_label = f"CUT: over the estimated {provider_label(budget)} prompt budget" if budget else f"CUT: over the {syn.MAX_SOURCE_CHARS}-character budget"
        if not synthesis_reached:
            cut_label = "NOT SENT: synthesis was not reached"
        elif packet is not None and not calls:
            cut_label = "NOT SENT: preflight rejected the request"
        mark = ("in rejected request" if rejected else "shown") if (e.document_id, e.element_id) in shown else cut_label
        lines.append(f"  {i:>2} {e.document_id}/{e.element_id:<14} {e.modality:<9} p{e.page:<3} {len(e.text):>5} chars  ({e.why})  [{mark}]")
    if out.get("document_ids") is not None:
        lines.insert(2, f"DOCUMENT SCOPE: {', '.join(out['document_ids']) or 'none'} ({out.get('document_route', '-')})")
    if out.get("retrieval_profile_used"):
        lines.insert(2, f"ADAPTIVE RETRIEVAL: {out['retrieval_profile_used']}")
    if out.get("complex_answer_policy_used"):
        lines.insert(2, "COMPLEX ANSWER POLICY: compact evidence packet + numbered review sources")
    if out.get("vision_status"):
        lines.insert(2, "CLOUD VISION: " + out["vision_status"] + " (observations unverified)")
    if visual := out.get("visual_match"):
        lines.insert(2, f"VISUAL MATCH: {visual['document_id']}/{visual['element_id']} p{visual['page']} similarity={visual['score']:.4f} method={visual.get('method', 'near_duplicate')}")
    searches = out.get("retrieval_queries") or []
    if searches:
        retained = {(e.document_id, e.element_id) for e in evidence}
        report = [f"RETRIEVAL PLAN: {len(searches)} completed search(es)"]
        for i, item in enumerate(searches, 1):
            keys = {tuple(k) for k in item["keys"]}
            report.append(f"  {i}. [{item['kind']}] {item['query']} | candidates={len(keys)}, "
                          f"merged={len(keys & retained)}, shown={len(keys & shown)}, "
                          f"direct hits shown={len({tuple(k) for k in item.get('direct', [])} & shown)}")
        report.append("  Candidate overlap is not proof of semantic coverage.")
        pos = next(i for i, line in enumerate(lines) if line.startswith("EVIDENCE ("))
        lines[pos:pos] = report
    technical = False
    for n, c in enumerate(calls, 1):
        res = c["res"]
        kind = c.get("kind", "synthesis")
        if res is None:
            technical = technical or kind not in ("vision", "cloud vision")
            lines.append(f"MODEL CALL {n} ({c['seconds']:.1f}s): error={c['error']} | HTTP status={c['status_code']} | stage={kind} | model={c.get('model', '-')}")
            continue
        content = res.message.content or ""
        reason = getattr(res, "finish_reason", None) or getattr(res, "done_reason", None)
        usage = getattr(res, "usage", None) or {"prompt_tokens": getattr(res, "prompt_eval_count", None),
                                                "completion_tokens": getattr(res, "eval_count", None)}
        sys_chars = sum(len(m["content"]) for m in c["messages"] if m["role"] == "system")
        usr_chars = sum(len(m["content"]) for m in c["messages"] if m["role"] != "system")
        parsed = _parse(content, kind)
        technical = technical or (kind not in ("vision", "cloud vision") and (parsed.startswith("INVALID") or reason == "length"))
        previews = (["  image observation output omitted (unverified photo data)"] if kind in ("vision", "cloud vision") else
                    [f"  output head: {content[:200]!r}", f"  output tail: {content[-120:]!r}"])
        lines += [f"MODEL CALL {n} ({c['seconds']:.1f}s): finish_reason={reason} | usage={usage} | schema sent={c['schema']} | stage={kind} | model={c.get('model', '-')}",
                  f"  prompt: system {sys_chars} chars + user {usr_chars} chars | output {len(content)} chars",
                  *previews, f"  parse: {parsed}"]
    notes = []
    if out.get("vision_status") == "failed":
        notes.append("cloud vision failed; local OCR and image retrieval remained available")
    if out.get("retrieval_error"):
        notes.append(out["retrieval_error"])
    if not evidence and not out.get("retrieval_error"):
        notes.append("retrieval returned nothing for this question" if "retrieve" in out["trace"] else "retrieval was not reached")
    if cut:
        detail = "omitted from the latest synthesis prompt" if budget else "never reached the model"
        notes.append(f"{len(cut)} of {len(evidence)} retrieved sources {detail} ({', '.join(e.element_id for e in cut)})")
    if rejected:
        notes.append("the last request was rejected by the model provider; its selected sources were not verified")
    if budget and synthesis_calls:
        usage = getattr(synthesis_calls[-1]["res"], "usage", None) or {}
        actual = usage.get("prompt_tokens")
        if isinstance(actual, int) and actual > budget["prompt_limit"]:
            label = provider_label(budget)
            notes.append(f"actual {label} prompt ({actual} tokens) exceeded the estimated limit; lower {label.upper()}_PROMPT_TOKENS")
    if any((getattr(c['res'], 'finish_reason', None) or getattr(c['res'], 'done_reason', None)) == "length" for c in calls):
        notes.append("an output was cut off (finish_reason=length): the generation budget is too small")
    if final.status == "failed":
        notes.append("TECHNICAL FAILURE: reported to the user as status 'failed' (not as missing evidence)")
    elif technical:
        notes.append("a first model output was unusable and the retry produced the final answer")
    if final.status in ("answered", "partial") and cut:
        notes.append("the answer was written without part of the evidence it was meant to use")
    if out.get("review_errors"):
        lines.append("REVIEW CONTRACT ERRORS:")
        lines.extend(f"  - {error}" for error in out["review_errors"])
    reviews = out.get("claim_reviews") or []
    if reviews:
        lines.append("CLAIM REVIEWS:")
        for i, review in enumerate(reviews, 1):
            lines.append(f"  Review {i}: {len(review['claims'])} claims; missing={review['missing'] or '-'}")
            for claim in review['claims']:
                lines.append(f"    [{claim['verdict']}] {claim['claim']} | {', '.join(claim['sources']) or '-'} | {claim['reason']}")
    if "judge_enabled" in trace:
        lines.append("SEMANTIC JUDGE: " + ("enabled" if trace["judge_enabled"] else "disabled (structural checks only)"))
    if trace.get("prompt"):
        lines.insert(1, f"PROMPT: {trace['prompt']}")
    lines += ["DIAGNOSIS:"] + [f"  - {x}" for x in notes or ["nothing abnormal in the mechanics (judge the content itself)"]]
    lines += ["FINAL ANSWER:", final.answer]
    if final.clarification_question:
        lines += ["CLARIFICATION:", final.clarification_question]
    lines += ["FINAL CITATIONS:"] + [f"  {c.document_id}/{c.element_id} p{c.page}" for c in final.citations]
    return "\n".join(lines)


def main(argv=None):
    from dotenv import load_dotenv

    from MantiClone.agent import runtime
    from MantiClone.ingest.load import connect

    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "groq", "cloudflare", "nvidia", "gemini", "gemma", "zai", "openrouter"])
    ap.add_argument("--equipment")
    ap.add_argument("--image", type=Path, help="Local photo or diagram")
    ap.add_argument("--allow-cloud-images", action="store_true", help="Explicitly authorize selected provider vision for this trace")
    ap.add_argument("--manual", help="Explicit indexed document ID")
    ap.add_argument("--no-mcp", action="store_true")
    ap.add_argument("--judge", action="store_true", help="Enable semantic verification and bounded repair")
    ap.add_argument("--single-retrieval", action="store_true", help="Disable decomposition for a controlled baseline")
    a = ap.parse_args(argv)
    load_dotenv()
    if a.backend == "cloudflare":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from providers import cloudflare_backend as cf
        from providers.cloudflare_quota import CloudflareQuota
        try:
            with CloudflareQuota() as quota, connect() as conn:
                settings = cf.CloudflareSettings.from_env()
                client, _ = cf.make_client(settings)
                tap = Tap(quota.wrap(client))
                graph, prompt, _ = cf.build_agent(conn, judge=a.judge, mcp=not a.no_mcp,
                    cloud_vision=a.allow_cloud_images, settings=settings, client=tap,
                    adaptive_retrieval=False if a.single_retrieval else None)
                trace = run_trace(graph, tap, a.question, a.equipment,
                                  image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
                trace.update(prompt=prompt["version"], judge_enabled=a.judge)
                print(render(trace))
                if quota.stop_reason:
                    print("CLOUDFLARE STOP: " + quota.stop_reason)
        except cf.CloudflareConfigError as exc:
            print("CLOUDFLARE CONFIG: " + str(exc))
            raise SystemExit(2) from None
        except Exception as exc:
            print("CLOUDFLARE ERROR: " + type(exc).__name__)
            raise SystemExit(1) from None
        return
    if a.backend == "nvidia":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from nvidia_provider import backend as nv
        from nvidia_provider.quota import NvidiaQuota
        try:
            with NvidiaQuota() as quota, connect() as conn:
                settings = nv.NvidiaSettings.from_env()
                client, _ = nv.make_client(settings)
                tap = Tap(quota.wrap(client))
                graph, prompt, _ = nv.build_agent(conn, judge=a.judge, mcp=not a.no_mcp,
                    cloud_vision=a.allow_cloud_images, settings=settings, client=tap,
                    adaptive_retrieval=False if a.single_retrieval else None)
                trace = run_trace(graph, tap, a.question, a.equipment,
                                  image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
                trace.update(prompt=prompt["version"], judge_enabled=a.judge)
                print(render(trace))
                if quota.stop_reason:
                    print("NVIDIA STOP: " + quota.stop_reason)
        except nv.NvidiaConfigError as exc:
            print("NVIDIA CONFIG: " + str(exc))
            raise SystemExit(2) from None
        except Exception as exc:
            print("NVIDIA ERROR: " + type(exc).__name__)
            raise SystemExit(1) from None
        return
    if a.backend == "gemini":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gemini_provider import backend as gm
        from gemini_provider.quota import GeminiQuota
        try:
            with GeminiQuota() as quota, connect() as conn:
                settings = gm.GeminiSettings.from_env()
                client, _ = gm.make_client(settings)
                tap = Tap(quota.wrap(client))
                graph, prompt, _ = gm.build_agent(conn, judge=a.judge, mcp=not a.no_mcp,
                    cloud_vision=a.allow_cloud_images, settings=settings, client=tap, clock=quota.processing_clock,
                    adaptive_retrieval=False if a.single_retrieval else None)
                trace = run_trace(graph, tap, a.question, a.equipment,
                                  image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
                trace.update(prompt=prompt["version"], judge_enabled=a.judge)
                print(render(trace))
                if quota.stop_reason:
                    print("GEMINI STOP: " + quota.stop_reason)
        except gm.GeminiConfigError as exc:
            print("GEMINI CONFIG: " + str(exc))
            raise SystemExit(2) from None
        except Exception as exc:
            print("GEMINI ERROR: " + type(exc).__name__)
            raise SystemExit(1) from None
        return
    if a.backend == "gemma":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gemma_provider import backend as gm
        from gemma_provider.quota import GemmaQuota
        try:
            with GemmaQuota() as quota, connect() as conn:
                settings = gm.GemmaSettings.from_env()
                client, _ = gm.make_client(settings)
                tap = Tap(quota.wrap(client))
                graph, prompt, _ = gm.build_agent(conn, judge=a.judge, mcp=not a.no_mcp,
                    cloud_vision=a.allow_cloud_images, settings=settings, client=tap, clock=quota.processing_clock,
                    adaptive_retrieval=False if a.single_retrieval else None)
                trace = run_trace(graph, tap, a.question, a.equipment,
                                  image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
                trace.update(prompt=prompt["version"], judge_enabled=a.judge)
                print(render(trace))
                if quota.stop_reason:
                    print("GEMMA STOP: " + quota.stop_reason)
        except gm.GemmaConfigError as exc:
            print("GEMMA CONFIG: " + str(exc))
            raise SystemExit(2) from None
        except Exception as exc:
            print("GEMMA ERROR: " + type(exc).__name__)
            raise SystemExit(1) from None
        return
    if a.backend == "zai":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from zai_provider import backend as za
        from zai_provider.quota import ZaiQuota
        quota = None
        try:
            with ZaiQuota() as quota, connect() as conn:
                settings = za.ZaiSettings.from_env()
                client, _ = za.make_client(settings)
                tap = Tap(quota.wrap(client))
                graph, prompt, _ = za.build_agent(conn, judge=a.judge, mcp=not a.no_mcp,
                    cloud_vision=a.allow_cloud_images, settings=settings, client=tap, clock=quota.processing_clock,
                    adaptive_retrieval=False if a.single_retrieval else None)
                trace = run_trace(graph, tap, a.question, a.equipment,
                                  image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
                trace.update(prompt=prompt["version"], judge_enabled=a.judge)
                print(render(trace))
                if quota.stop_reason:
                    print("ZAI STOP: " + quota.stop_reason)
                    raise SystemExit(1)
        except za.ZaiConfigError as exc:
            print("ZAI CONFIG: " + str(exc))
            raise SystemExit(2) from None
        except Exception as exc:
            print("ZAI ERROR: " + (getattr(quota, "stop_reason", None) or type(exc).__name__))
            raise SystemExit(1) from None
        return
    if a.backend == "openrouter":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from openrouter_provider import backend as op
        from openrouter_provider.quota import OpenRouterQuota
        quota = None
        try:
            with OpenRouterQuota() as quota, connect() as conn:
                settings = op.OpenRouterSettings.from_env()
                client, _ = op.make_client(settings)
                tap = Tap(quota.wrap(client))
                graph, prompt, _ = op.build_agent(conn, judge=a.judge, mcp=not a.no_mcp,
                    cloud_vision=a.allow_cloud_images, settings=settings, client=tap, clock=quota.processing_clock,
                    adaptive_retrieval=False if a.single_retrieval else None)
                trace = run_trace(graph, tap, a.question, a.equipment,
                                  image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
                trace.update(prompt=prompt["version"], judge_enabled=a.judge)
                print(render(trace))
                if quota.stop_reason:
                    print("OPENROUTER STOP: " + quota.stop_reason)
                    raise SystemExit(1)
        except op.OpenRouterConfigError as exc:
            print("OPENROUTER CONFIG: " + str(exc))
            raise SystemExit(2) from None
        except Exception as exc:
            print("OPENROUTER ERROR: " + (getattr(quota, "stop_reason", None) or type(exc).__name__))
            raise SystemExit(1) from None
        return
    taps = []
    real = runtime.make_client

    def tapped(backend="ollama"):
        client, model = real(backend)
        taps.append(Tap(client))
        return taps[-1], model

    runtime.make_client = tapped
    with connect() as conn:
        graph, prompt, _ = runtime.build_agent(conn, judge=a.judge, mcp=not a.no_mcp, backend=a.backend,
                                                adaptive_retrieval=False if a.single_retrieval else None)
        trace = run_trace(graph, taps[0], a.question, a.equipment,
                          image=a.image.read_bytes() if a.image else None, manual_id=a.manual)
        trace["prompt"] = prompt["version"]
        trace["judge_enabled"] = a.judge
        print(render(trace))


if __name__ == "__main__":
    main()
