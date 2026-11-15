"""Dumps the project's code into review_dump/part*.txt (numbered lines, secrets redacted) for a full code review.
Skips data/, models/, .venv, .git, caches, results, .env files and lock files; never splits a file across parts.
Usage (repo root): uv run python scripts/dump_for_review.py"""
import re
import sys
from pathlib import Path

SKIP_DIRS = {".venv", ".git", "data", "models", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache",
             ".ruff_cache", "review_dump", "results", "build", "dist", ".idea", ".vscode"}
EXT = {".py", ".sql", ".yaml", ".yml", ".toml", ".md", ".cfg", ".ini", ".ps1"}
NAMES = {".gitignore", ".dockerignore", "Dockerfile", "docker-compose.yml", "docker-compose.yaml"}
MAX_FILE = 200_000
PART_LIMIT = 300_000  # characters per part file: small enough to paste or upload in one go
PARTS = [("agent_mcp_ingest", ("src/MantiClone/agent/", "src/MantiClone/mcp_server/", "src/MantiClone/ingest/")),
         ("retrieval_generation_eval", ("src/",)), ("tests", ("tests/",)), ("rest", ("",))]

_URL = re.compile(r"(?<=://)([^:/\s@]+):([^@\s]+)@")
_KEY = r"\w*(?:password|passwd|secret|token|api[_-]?key)\w*"
_CONFIG = re.compile(rf"(?i)\b({_KEY})([\"']?\s*[:=]\s*[\"']?)(?![\s$\[])([^\s\"'#,]+)")
_LITERAL = re.compile(rf"(?i)\b({_KEY}\s*=\s*)([\"'])[^\"'\n]{{12,}}\2")


def redact(line: str, suffix: str) -> str:
    line = _URL.sub(r"\1:[REDACTED]@", line)
    if suffix in (".py", ".ps1"):
        return _LITERAL.sub(r"\1\2[REDACTED]\2", line)
    return _CONFIG.sub(r"\1\2[REDACTED]", line)


def wanted(rel: Path, size: int) -> bool:
    if any(p in SKIP_DIRS or p.endswith(".egg-info") for p in rel.parts[:-1]) or size > MAX_FILE:
        return False
    name = rel.name
    if name.startswith(".env") or name == "uv.lock":
        return False
    return rel.suffix in EXT or name in NAMES or rel.as_posix() in ("eval/manual_labels.jsonl",) \
        or (rel.parts[0] == "eval" and name.endswith("_set.jsonl"))


def collect(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and wanted(p.relative_to(root), p.stat().st_size))


def render(root: Path, path: Path) -> tuple[str, int]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    body = "\n".join(f"{i:>4} | {redact(l, path.suffix)}" for i, l in enumerate(lines, 1))
    return f"=== {path.relative_to(root).as_posix()} ({len(lines)} lines) ===\n{body}\n", len(lines)


def dump(root: Path, out: Path, limit: int = PART_LIMIT) -> list[str]:
    out.mkdir(exist_ok=True)
    for old in out.glob("*"):
        old.unlink()
    grouped: dict[str, list[tuple[str, int, str]]] = {name: [] for name, _ in PARTS}
    for path in collect(root):
        rel = path.relative_to(root).as_posix()
        name = next(n for n, prefixes in PARTS if rel.startswith(prefixes))
        text, n = render(root, path)
        grouped[name].append((rel, n, text))
    manifest, written, idx = [], [], 0
    for name, _ in PARTS:
        chunk, size, k = [], 0, 1
        for rel, n, text in grouped[name] + [(None, 0, None)]:
            if text is None or (chunk and size + len(text) > limit):
                if chunk:
                    idx += 1
                    fname = f"part{idx}_{name}{'' if (k == 1 and text is None) else f'_{k}'}.txt"
                    (out / fname).write_text("".join(chunk), encoding="utf-8")
                    written.append(fname)
                    chunk, size, k = [], 0, k + 1
            if text is not None:
                chunk.append(text)
                size += len(text)
                manifest.append(f"{name:<28} {n:>5} lines  {rel}")
    (out / "manifest.txt").write_text("\n".join(manifest) + f"\n\n{len(manifest)} files\n", encoding="utf-8")
    return written


if __name__ == "__main__":
    root = Path.cwd()
    written = dump(root, root / "review_dump")
    for f in written:
        print(f"{(root / 'review_dump' / f).stat().st_size // 1024:>5} KB  review_dump/{f}")
    print("manifest: review_dump/manifest.txt   (secrets redacted; check the parts before sharing)")
    sys.exit(0)
