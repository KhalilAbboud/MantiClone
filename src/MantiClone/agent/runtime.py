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
from MantiClone.mcp_server.auth import mint_auth_token, secret_from_env

from MantiClone.ingest.describe import DEFAULT_VLM_MODEL

from .deps import make_retrieve_fn
from .timing import TimedClient
from .graph import AgentConfig, Deps, build_graph
from .mcp_client import MCPMaintenanceClient

ANSWER_PROMPT_DEFAULT = "v3"  # measured: dev set 9/9, clean held-out set 10/10; override with ANSWER_PROMPT


def make_fetch_tickets_fn(client: MCPMaintenanceClient | None = None):
    mcp_client = client or MCPMaintenanceClient()

    def fetch_tickets(equipment_id: str, user: dict) -> list[dict]:
        if not user.get("id") or not user.get("groups"):  # never default to a privileged group
            raise PermissionError("utilisateur sans identité ou sans groupe d'accès")
        secret = secret_from_env()
        auth_token = mint_auth_token(user["id"], user["groups"], secret)
        return mcp_client.get_equipment_history_sync(equipment_id, auth_token)  # full history, closed ones too

    return fetch_tickets


def load_prompt(name: str) -> dict:
    return yaml.safe_load(Path(f"prompts/{name}.yaml").read_text(encoding="utf-8"))


def make_client():
    load_dotenv()
    return TimedClient(Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1800)), \
        os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL)


def build_agent(conn, timeout_s: float = 900, judge: bool = True, mcp: bool = True):
    """Returns (graph, prompt, model). The spec's 60 s timeout assumes a GPU; a laptop needs minutes."""
    client, model = make_client()
    prompt = load_prompt(f"answer_{os.environ.get('ANSWER_PROMPT', ANSWER_PROMPT_DEFAULT)}")
    fetch_tickets = make_fetch_tickets_fn() if mcp else None
    deps = Deps(make_retrieve_fn(conn, default_embedder()), make_synthesize_fn(client, model, prompt),
                make_analyze_fn(client, model, load_prompt("visual_analysis_v1")),
                judge=make_judge_fn(client, model, load_prompt(f"evidence_check_{os.environ.get('JUDGE_PROMPT', 'v2')}")) if judge else None,
                fetch_tickets=fetch_tickets)
    return build_graph(deps, AgentConfig(timeout_s=timeout_s)), prompt, model
