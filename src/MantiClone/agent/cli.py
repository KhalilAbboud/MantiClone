"""Ask one question end to end.  Usage: python -m MantiClone.agent.cli "question" [--timeout 900]"""
import argparse
import time
from pathlib import Path

from dotenv import load_dotenv

from MantiClone.generation.citations import check_citations
from MantiClone.ingest.load import connect

from .graph import run_agent
from .runtime import build_agent


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--timeout", type=float, default=900, help="seconds; the spec's 60 s assumes a GPU")
    ap.add_argument("--group", default="maintenance")
    ap.add_argument("--photo", help="path to a photo of the panel")
    args = ap.parse_args()

    with connect() as conn:
        graph, prompt, model = build_agent(conn, args.timeout)
        t0 = time.time()
        image = Path(args.photo).read_bytes() if args.photo else None
        out = run_agent(graph, args.question, {"id": "cli", "groups": [args.group]}, image=image)
        elapsed = time.time() - t0

    final = out["final"]
    if out.get("observations"):
        print("\nobservations sur la photo (non vérifiées):", out["observations"])
    print(f"\nstatus: {final.status}\n\n{final.answer}")
    if final.clarification_question:
        print(f"\nquestion de clarification: {final.clarification_question}")
    if final.citations:
        by_id = {c.citation.element_id: c for c in check_citations(final, out.get("evidence", []))}
        print("\ncitations:")
        for c in final.citations:
            print(f"  {'OK ' if by_id[c.element_id].ok else 'KO '} {c.document_id} p{c.page} {c.element_id}")
    for u in final.uncertainties:
        print(f"incertitude: {u}")
    print("\nevidence:", ", ".join(f"{e.element_id} ({e.why})" for e in out.get("evidence", [])) or "-")
    print(f"path: {' > '.join(out['trace'])} | model calls: {out['llm_calls']} | {elapsed:.0f}s | "
          f"prompt {prompt['version']} | {model}")


if __name__ == "__main__":
    main()
