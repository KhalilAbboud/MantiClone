"""Copy ALL Python files, verbatim, into ONE markdown file. Nothing is redacted or rewritten.
Usage (repo root): uv run python scripts/py_to_md.py [--out review_dump/all_python.md]"""
import argparse
import re
from pathlib import Path

SKIP = {".venv", ".git", "data", "models", "review_dump", "__pycache__", ".pytest_cache", "node_modules", "build", "dist"}


def build(root: Path) -> tuple[str, int]:
    parts, n = [], 0
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if set(rel.parts[:-1]) & SKIP:
            continue
        code = p.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n").rstrip("\n")
        longest = max((len(m) for m in re.findall(r"`+", code)), default=0)
        fence = "`" * max(3, longest + 1)  # a fence longer than any backtick run inside the file
        parts.append(f"## `{rel.as_posix()}`\n\n{fence}python\n{code}\n{fence}\n")
        n += 1
    return f"# Project code ({n} Python files)\n\n" + "\n".join(parts), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="review_dump/all_python.md")
    a = ap.parse_args()
    text, n = build(Path.cwd())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{n} files, {len(text) // 1024} KB -> {out}")


if __name__ == "__main__":
    main()
