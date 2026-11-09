"""Wires the real dependencies (database retrieval + Ollama) into the graph."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from ollama import Client

from MantiClone.generation.judge import make_judge_fn
from MantiClone.generation.synthesize import make_synthesize_fn
from MantiClone.generation.vision import make_analyze_fn
from MantiClone.ingest.load import default_embedder

from .deps import make_retrieve_fn
from .graph import AgentConfig, Deps, build_graph


def load_prompt(name: str) -> dict:
    return yaml.safe_load(Path(f"prompts/{name}.yaml").read_text(encoding="utf-8"))


def make_client():
    load_dotenv()
    return Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1800), \
        os.environ.get("VLM_MODEL", "qwen3-vl:4b-instruct")


def build_agent(conn, timeout_s: float = 900, judge: bool = True):
    """Returns (graph, prompt, model). The spec's 60 s timeout assumes a GPU; a laptop needs minutes."""
    client, model = make_client()
    prompt = load_prompt(f"answer_{os.environ.get('ANSWER_PROMPT', 'v2')}")
    deps = Deps(make_retrieve_fn(conn, default_embedder()), make_synthesize_fn(client, model, prompt),
                make_analyze_fn(client, model, load_prompt("visual_analysis_v1")),
                judge=make_judge_fn(client, model, load_prompt(f"evidence_check_{os.environ.get('JUDGE_PROMPT', 'v2')}")) if judge else None)
    return build_graph(deps, AgentConfig(timeout_s=timeout_s)), prompt, model
