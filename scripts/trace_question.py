"""Why did this question get this answer? Runs one question through the whole pipeline and prints what retrieval found,
what the model was actually given, how each model call ended, and what the final status rests on.
Usage: uv run python scripts/trace_question.py "question" [--backend groq] [--equipment SAN-LAB-2000] [--no-mcp]"""
import argparse
import time

from MantiClone.agent.graph import run_agent
from MantiClone.generation import synthesize as syn
from MantiClone.generation.schema import AnswerOut

USER = {"id": "trace", "groups": ["maintenance"]}


class Tap:
    """Wraps a model client and keeps every call: what was sent, what came back, how long it took."""

    def __init__(self, client):
        self._client, self.calls = client, []

    def chat(self, **kw):
        t0 = time.time()
        res = self._client.chat(**kw)
        self.calls.append({"messages": kw.get("messages") or [], "schema": bool(kw.get("format")), "seconds": time.time() - t0, "res": res})
        return res

    def __getattr__(self, name):
        return getattr(self._client, name)


def run_trace(graph, tap: Tap, question: str, equipment: str | None = None) -> dict:
    tap.calls.clear()
    out = run_agent(graph, question, USER, equipment_id=equipment)
    return {"question": question, "out": out, "calls": list(tap.calls)}


def _parse(content: str) -> str:
    try:
        return f"OK status={AnswerOut.model_validate_json(content or '').status}"
    except Exception as e:  # shown, not raised: this is a diagnostic
        return "INVALID " + " ".join(str(e).split())[:140]


def render(trace: dict) -> str:
    out, calls = trace["out"], trace["calls"]
    final = out["final"]
    evidence = out.get("evidence") or []
    shown = {(e.document_id, e.element_id) for e in syn.shown_evidence(evidence)}
    cut = [e for e in evidence if (e.document_id, e.element_id) not in shown]
    lines = [f"QUESTION: {trace['question']}",
             f"PATH: {' > '.join(out['trace'])} | final status: {final.status} | model calls: {len(calls)} | retries: {out.get('retries', 0)}",
             f"UNCERTAINTIES: {final.uncertainties or '-'}", f"EVIDENCE ({len(evidence)} items, {len(shown)} shown to the model):"]
    for i, e in enumerate(evidence, 1):
        mark = "shown" if (e.document_id, e.element_id) in shown else f"CUT: over the {syn.MAX_SOURCE_CHARS}-character budget"
        lines.append(f"  {i:>2} {e.element_id:<14} {e.modality:<9} p{e.page:<3} {len(e.text):>5} chars  ({e.why})  [{mark}]")
    technical = False
    for n, c in enumerate(calls, 1):
        res = c["res"]
        content = res.message.content or ""
        reason = getattr(res, "finish_reason", None) or getattr(res, "done_reason", None)
        usage = getattr(res, "usage", None) or {"prompt_tokens": getattr(res, "prompt_eval_count", None),
                                                "completion_tokens": getattr(res, "eval_count", None)}
        sys_chars = sum(len(m["content"]) for m in c["messages"] if m["role"] == "system")
        usr_chars = sum(len(m["content"]) for m in c["messages"] if m["role"] != "system")
        parsed = _parse(content)
        technical = technical or parsed.startswith("INVALID") or reason == "length"
        lines += [f"MODEL CALL {n} ({c['seconds']:.1f}s): finish_reason={reason} | usage={usage} | schema sent={c['schema']}",
                  f"  prompt: system {sys_chars} chars + user {usr_chars} chars | output {len(content)} chars",
                  f"  output head: {content[:200]!r}", f"  output tail: {content[-120:]!r}", f"  parse: {parsed}"]
    notes = []
    if not evidence:
        notes.append("retrieval returned nothing for this question")
    if cut:
        notes.append(f"{len(cut)} of {len(evidence)} retrieved sources never reached the model ({', '.join(e.element_id for e in cut)})")
    if any((getattr(c['res'], 'finish_reason', None) or getattr(c['res'], 'done_reason', None)) == "length" for c in calls):
        notes.append("an output was cut off (finish_reason=length): the generation budget is too small")
    if technical and final.status == "insufficient_evidence":
        notes.append("TECHNICAL FAILURE (unusable model output) is reported to the user as insufficient_evidence")
    if technical and final.status != "insufficient_evidence":
        notes.append("a first model output was unusable and the retry produced the final answer")
    if final.status == "answered" and cut:
        notes.append("the answer was written without part of the evidence it was meant to use")
    lines += ["DIAGNOSIS:"] + [f"  - {x}" for x in notes or ["nothing abnormal in the mechanics (judge the content itself)"]]
    return "\n".join(lines)


def main(argv=None):
    from dotenv import load_dotenv

    from MantiClone.agent import runtime
    from MantiClone.ingest.load import connect

    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "groq"])
    ap.add_argument("--equipment")
    ap.add_argument("--no-mcp", action="store_true")
    a = ap.parse_args(argv)
    load_dotenv()
    taps = []
    real = runtime.make_client

    def tapped(backend="ollama"):
        client, model = real(backend)
        taps.append(Tap(client))
        return taps[-1], model

    runtime.make_client = tapped
    with connect() as conn:
        graph, _, _ = runtime.build_agent(conn, judge=False, mcp=not a.no_mcp, backend=a.backend)
        print(render(run_trace(graph, taps[0], a.question, a.equipment)))


if __name__ == "__main__":
    main()
