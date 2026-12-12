"""Wires the real dependencies (database retrieval + Ollama) into the graph."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from ollama import Client

from MantiClone.generation.judge import make_judge_fn
from MantiClone.generation.claim_review import make_claim_judge
from MantiClone.generation.synthesize import make_synthesize_fn
from MantiClone.generation.vision import make_analyze_fn
from MantiClone.generation.cloud_vision import make_cloud_analyze_fn
from MantiClone.ingest.load import default_embedder
from MantiClone.mcp_server.auth import mint_auth_token, secret_from_env

from MantiClone.ingest.describe import DEFAULT_VLM_MODEL

from MantiClone.retrieval.clip import text_encoder
from MantiClone.retrieval.scope import route_documents
from MantiClone.retrieval.clip_photo import make_photo_match_fn

from MantiClone.ingest.ocr import tesseract_ocr

from .deps import make_retrieve_fn
from .timing import TimedClient
from .graph import AgentConfig, Deps, build_graph
from .mcp_client import MCPMaintenanceClient

ANSWER_PROMPT_DEFAULT = "v4"  # v3 remains selectable for historical comparisons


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


class ConfigError(EnvironmentError):
    """A setup problem whose message is written for the user: the page shows it (other errors show their type only)."""


def make_client(backend: str = "ollama"):
    if backend not in ("ollama", "groq"):
        raise ConfigError("Backend inconnu ou retire.")
    load_dotenv()
    if backend == "groq":
        try:
            from openai import OpenAI as _OAI
        except ImportError as e:
            raise ConfigError("openai n'est pas installé : uv add openai (ou reconstruire l'image Docker)") from e
        from .groq_compat import GroqCompat
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise ConfigError("GROQ_API_KEY n'est pas défini dans .env")
        model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        return GroqCompat(_OAI(api_key=key, base_url="https://api.groq.com/openai/v1",
                             max_retries=0)), model  # GroqCompat owns the 429 retry policy
    return TimedClient(Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1800)), \
        os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL)


def build_agent(conn, timeout_s: float = 900, judge: bool = True, mcp: bool = True, clip: bool | None = None,
                images: int | None = None, backend: str = "ollama", adaptive_retrieval: bool | None = None,
                photo_clip: bool | None = None, groq_vision: bool | None = None,
                semantic_classifier=None):
    """Returns (graph, prompt, model). The spec's 60 s timeout assumes a GPU; a laptop needs minutes."""
    if semantic_classifier is not None and (backend != "groq" or not judge):
        raise ConfigError("Le profil multiagent exige Groq et la verification des reponses.")
    client, model = make_client(backend=backend)
    prompt = load_prompt("answer_v4" if semantic_classifier is not None else
                         f"answer_{os.environ.get('ANSWER_PROMPT', ANSWER_PROMPT_DEFAULT)}")
    fetch_tickets = make_fetch_tickets_fn() if mcp else None
    if clip is None:  # image search is off until measured on the retrieval eval (eval/run_retrieval_eval.py --clip)
        clip = os.environ.get("MAINTIDOC_CLIP", "0") == "1"
    if photo_clip is None:
        photo_clip = os.environ.get("MAINTIDOC_CLIP_PHOTO", "0") == "1"
    if images is None:  # figures sent to the answer model: off until measured (MAINTIDOC_IMAGES=1), at most 2
        images = int(os.environ.get("MAINTIDOC_IMAGES", "0"))
    images = 0 if backend == "groq" else max(0, min(images, 2))  # Groq synthesis stays text-only: no manual images sent
    retrieve = make_retrieve_fn(conn, default_embedder(), clip_text=text_encoder()) if clip else make_retrieve_fn(conn, default_embedder())
    try:  # a photo is read with OCR whatever the model: it needs only Tesseract
        ocr_fn, _ = tesseract_ocr()
    except (RuntimeError, ImportError):
        ocr_fn = None
    if groq_vision is None:
        groq_vision = os.environ.get("MAINTIDOC_GROQ_VISION", "0") == "1"
    cloud_vision = backend == "groq" and groq_vision
    if cloud_vision:
        analyze = make_cloud_analyze_fn(client, load_prompt("visual_analysis_v2"))
    else:
        analyze = None if backend == "groq" else make_analyze_fn(client, model, load_prompt("visual_analysis_v1"))
    v4 = prompt.get("version") == "v4"
    judge_version = "v3" if semantic_classifier is not None else os.environ.get("JUDGE_PROMPT", "v3" if v4 and backend == "groq" else "v2")
    claim_judge = legacy_judge = None
    if judge:
        judge_model = os.environ.get("GROQ_JUDGE_MODEL", model) if backend == "groq" else model
        if judge_version == "v3" and v4:
            claim_judge = make_claim_judge(client, judge_model, load_prompt("evidence_check_v3"))
        else:
            legacy_judge = make_judge_fn(client, judge_model, load_prompt(f"evidence_check_{judge_version if judge_version != 'v3' else 'v2'}"))
    deps = Deps(retrieve, make_synthesize_fn(client, model, prompt, images=images), analyze,
                judge=legacy_judge, claim_judge=claim_judge,
                fetch_tickets=fetch_tickets, ocr=ocr_fn, document_router=route_documents,
                match_photo=make_photo_match_fn(conn, clip_enabled=photo_clip), cloud_vision=cloud_vision)
    if semantic_classifier is not None:
        if not v4 or claim_judge is None:
            raise ConfigError("Le profil multiagent exige answer_v4 et le juge de revendications v3.")
        deps.semantic_classifier = semantic_classifier
    if adaptive_retrieval is None:
        adaptive_retrieval = prompt.get("version") == "v4" and os.environ.get("MAINTIDOC_ADAPTIVE_RETRIEVAL", "1") == "1"
    return build_graph(deps, AgentConfig(timeout_s=timeout_s, localize_replies=prompt.get("version") == "v4",
                                         adaptive_retrieval=adaptive_retrieval, strict_output=v4)), prompt, model
