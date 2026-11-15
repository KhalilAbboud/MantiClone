"""Probe: ask the local VLM to describe one extracted figure. Usage: python scripts/describe_figure.py FIG-02"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from ollama import Client

from MantiClone.ingest.describe import DEFAULT_VLM_MODEL

PROMPT = (
    "Décris uniquement ce qui est visible sur ce schéma : titres, étiquettes de texte recopiées telles "
    "quelles, formes, et connexions (quelle boîte est reliée à quelle boîte). N'interprète pas, ne pose "
    "aucun diagnostic, n'ajoute aucune information absente de l'image. "
    "Si un texte est illisible, écris [illisible]."
)

load_dotenv()
fig = sys.argv[1] if len(sys.argv) > 1 else "FIG-02"
path = next(Path("data/processed/figures").glob(f"{fig}.*"))
client = Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=900)
t0 = time.time()
res = client.chat(
    model=os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL),
    messages=[{"role": "user", "content": PROMPT, "images": [path.read_bytes()]}],
    options={"temperature": 0, "num_ctx": 4096, "num_predict": 500},
)
print(f"[{path.name} | {time.time() - t0:.0f}s]")
print(res.message.content or f"(empty content) raw message: {res.message}")
