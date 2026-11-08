"""Ask one question end to end.  Usage: python -m MantiClone.agent.cli "question" [--timeout 900]"""
import argparse
import os
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from ollama import Client

from MantiClone.generation.citations import check_citations
from MantiClone.generation.synthesize import make_synthesize_fn
from MantiClone.ingest.load import connect, default_embedder

from .deps import make_retrieve_fn
from .graph import AgentConfig, Deps, build_graph, run_agent


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--timeout", type=float, default=900, help="seconds; the spec's 60 s assumes a GPU")
    ap.add_argument("--group", default="maintenance")
    args = ap.parse_args()

    prompt = yaml.safe_load(Path("prompts/answer_v1.yaml").read_text(encoding="utf-8"))
    model = os.environ.get("VLM_MODEL", "qwen3-vl:4b-instruct")
    client = Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1800)
    with connect() as conn:
        deps = Deps(make_retrieve_fn(conn, default_embedder()), make_synthesize_fn(client, model, prompt))
        graph = build_graph(deps, AgentConfig(timeout_s=args.timeout))
        t0 = time.time()
        out = run_agent(graph, args.question, {"id": "cli", "groups": [args.group]})
        elapsed = time.time() - t0

    final = out["final"]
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
