"""Static checks of the Docker files: no container is built here, but the mistakes that bite are visible in the text."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_the_db_service_is_what_it_was():
    db = COMPOSE["services"]["db"]
    assert db["image"] == "pgvector/pgvector:pg16" and db["ports"] == ["5432:5432"]  # the laptop's pytest and CLI still use it
    assert "pgdata:/var/lib/postgresql/data" in db["volumes"] and "./db/init:/docker-entrypoint-initdb.d" in db["volumes"]
    assert db["environment"]["POSTGRES_PASSWORD"] == "${POSTGRES_PASSWORD}" and "healthcheck" in db


def test_the_app_waits_for_a_healthy_database_and_reaches_it_by_service_name():
    app = COMPOSE["services"]["app"]
    assert app["depends_on"] == {"db": {"condition": "service_healthy"}}
    url = app["environment"]["DATABASE_URL"]
    assert "@db:5432/manticlone" in url and "localhost" not in url and "${POSTGRES_PASSWORD}" in url


def test_the_laptop_env_file_is_not_injected_into_the_container():
    assert "env_file" not in COMPOSE["services"]["app"]  # its DATABASE_URL and OLLAMA_HOST say localhost


def test_ollama_is_reached_on_the_host():
    app = COMPOSE["services"]["app"]
    assert app["environment"]["OLLAMA_HOST"] == "${DOCKER_OLLAMA_HOST:-http://host.docker.internal:11434}"
    assert "host.docker.internal:host-gateway" in app["extra_hosts"]
    assert app["environment"]["VLM_MODEL"] == "${VLM_MODEL:-qwen3-vl:4b-instruct}"


def test_secrets_are_substituted_never_written_in_the_file():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert COMPOSE["services"]["app"]["environment"]["MCP_SECRET"] == "${MCP_SECRET}"
    assert not re.search(r"(?i)(password|secret)\s*:\s*(?!\$\{)\S", text.replace("POSTGRES_USER", ""))


def test_experimental_switches_stay_off_by_default():
    env = COMPOSE["services"]["app"]["environment"]
    assert env["MAINTIDOC_CLIP"] == "${MAINTIDOC_CLIP:-0}" and env["MAINTIDOC_IMAGES"] == "${MAINTIDOC_IMAGES:-0}"


def test_state_survives_the_container():
    app, volumes = COMPOSE["services"]["app"], COMPOSE["volumes"]
    assert "./data:/app/data" in app["volumes"]  # users, audit log, the manual, caches
    assert "hfcache:/home/app/.cache/huggingface" in app["volumes"] and {"pgdata", "hfcache"} <= set(volumes)
    assert app["ports"] == ["8501:8501"]


def test_every_variable_without_a_default_is_documented_in_env_example():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    needed = set(re.findall(r"\$\{([A-Z_]+)\}", text))
    documented = set(re.findall(r"^([A-Z_]+)=", (ROOT / ".env.example").read_text(encoding="utf-8"), re.M))
    assert needed == {"POSTGRES_PASSWORD", "MCP_SECRET"} and needed <= documented, (needed, documented)


# ---- Dockerfile ----------------------------------------------------------------------------------------------------------------
def test_the_image_matches_the_project_python_and_ships_tesseract_with_french():
    assert re.search(r"^FROM python:3\.14", DOCKERFILE, re.M)  # pyproject requires >=3.14
    assert "tesseract-ocr tesseract-ocr-fra" in DOCKERFILE


def test_torch_is_the_cpu_build_and_the_cuda_pins_are_dropped():
    assert "--torch-backend cpu" in DOCKERFILE and "grep -viE '^(nvidia-|cuda-|triton)'" in DOCKERFILE
    assert "--no-emit-project" in DOCKERFILE and "uv sync" not in DOCKERFILE  # the package dir is src/MantiClone, not manticlone


def test_the_code_is_found_the_laptop_way_and_runs_as_a_normal_user():
    assert "PYTHONPATH=/app/src" in DOCKERFILE and "USER app" in DOCKERFILE
    assert "HF_HOME=/home/app/.cache/huggingface" in DOCKERFILE and "chown -R app:app /app/data /home/app" in DOCKERFILE


def test_the_container_listens_on_all_interfaces_in_headless_mode():
    cmd = DOCKERFILE.strip().splitlines()[-1]
    assert cmd.startswith("CMD") and "streamlit" in cmd and "--server.address=0.0.0.0" in cmd and "--server.headless=true" in cmd
    assert "HEALTHCHECK" in DOCKERFILE and "/_stcore/health" in DOCKERFILE


def test_nothing_secret_or_heavy_is_copied_into_the_image():
    copies = re.findall(r"^COPY (?:--from=\S+ )?(.+)$", DOCKERFILE, re.M)
    sources = {tok for line in copies for tok in line.split()[:-1]}
    assert not {".env", "data", "models", ".git"} & sources
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {".env", "data", ".venv", ".git", "models"} <= set(ignore)


@pytest.mark.parametrize("path", ["src", "prompts", "scripts", "eval", "db", "app.py", "pyproject.toml"])
def test_what_the_image_copies_exists(path):
    assert (ROOT / path).exists() and re.search(rf"^COPY .*\b{re.escape(path)}\b", DOCKERFILE, re.M)


def test_the_dockerfile_uses_unix_line_endings():
    assert b"\r" not in (ROOT / "Dockerfile").read_bytes()  # a CRLF breaks the RUN continuations
