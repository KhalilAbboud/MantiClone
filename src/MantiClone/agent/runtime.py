"""Wires the real dependencies (database retrieval + Ollama) into the graph."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from ollama import Client

from MantiClone.generation.synthesize import make_synthesize_fn
from MantiClone.generation.vision import make_analyze_fn
from MantiClone.ingest.load import default_embedder

from .deps import make_retrieve_fn
from .graph import AgentConfig, Deps, build_graph


def build_agent(conn, timeout_s: float = 900):
    """Returns (graph, prompt, model). The spec's 60 s timeout assumes a GPU; a laptop needs minutes."""
    load_dotenv()
    version = os.environ.get("ANSWER_PROMPT", "v2")
    prompt = yaml.safe_load(Path(f"prompts/answer_{version}.yaml").read_text(encoding="utf-8"))
    vision_prompt = yaml.safe_load(Path("prompts/visual_analysis_v1.yaml").read_text(encoding="utf-8"))
    model = os.environ.get("VLM_MODEL", "qwen3-vl:4b-instruct")
    client = Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1800)
    deps = Deps(make_retrieve_fn(conn, default_embedder()), make_synthesize_fn(client, model, prompt),
                make_analyze_fn(client, model, vision_prompt))
    return build_graph(deps, AgentConfig(timeout_s=timeout_s)), prompt, model
