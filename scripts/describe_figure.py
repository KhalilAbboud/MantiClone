"""Probe one extracted figure with the local VLM. Pass a figure ID or an exact image path."""
import argparse
import os
import time
from pathlib import Path

PROMPT = (
    "Décris uniquement ce qui est visible sur ce schéma : titres, étiquettes de texte recopiées telles "
    "quelles, formes, et connexions (quelle boîte est reliée à quelle boîte). N'interprète pas, ne pose "
    "aucun diagnostic, n'ajoute aucune information absente de l'image. "
    "Si un texte est illisible, écris [illisible]."
)

def resolve_figure(value: str, root: Path = Path("data/processed/figures")) -> Path:
    """Accept an exact path, or a unique figure ID across legacy and namespaced files."""
    direct = Path(value)
    if direct.is_file():
        return direct
    matches = sorted(p for p in root.rglob("*") if p.is_file() and p.stem == value)
    if not matches:
        raise FileNotFoundError(f"Figure not found: {value}")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous figure {value}; pass an exact image path:\n" + "\n".join(map(str, matches)))
    return matches[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("figure", nargs="?", default="FIG-02", help="Figure ID or exact image path")
    args = ap.parse_args(argv)
    try:
        path = resolve_figure(args.figure)
    except (ValueError, FileNotFoundError) as e:
        ap.error(str(e))
    from dotenv import load_dotenv
    from ollama import Client
    from MantiClone.ingest.describe import DEFAULT_VLM_MODEL

    load_dotenv()
    client = Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=900)
    t0 = time.time()
    res = client.chat(
        model=os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL),
        messages=[{"role": "user", "content": PROMPT, "images": [path.read_bytes()]}],
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 500},
    )
    print(f"[{path} | {time.time() - t0:.0f}s]")
    print(res.message.content or f"(empty content) raw message: {res.message}")


if __name__ == "__main__":
    main()
