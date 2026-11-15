"""All the project's Python code in ONE markdown file (secrets redacted), for a full review.
Usage (repo root): uv run python scripts/dump_py_md.py [--only src] [--skip tests eval] [--out review_dump/all_python.md]"""
import argparse
from pathlib import Path

from dump_for_review import collect, redact


def build(root: Path, only: list[str], skip: list[str]) -> tuple[str, int]:
    parts, n = [], 0
    for path in collect(root):
        rel = path.relative_to(root).as_posix()
        if path.suffix != ".py" or (only and not rel.startswith(tuple(only))) or (skip and rel.startswith(tuple(skip))):
            continue
        code = "\n".join(redact(l, ".py") for l in path.read_text(encoding="utf-8", errors="replace").splitlines())
        parts.append(f"## `{rel}`\n\n```python\n{code}\n```\n")
        n += 1
    return f"# Project code ({n} Python files)\n\n" + "\n".join(parts), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[], help="path prefixes to keep, e.g. src")
    ap.add_argument("--skip", nargs="*", default=[], help="path prefixes to drop, e.g. tests")
    ap.add_argument("--out", default="review_dump/all_python.md")
    args = ap.parse_args()
    text, n = build(Path.cwd(), args.only, args.skip)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{n} files, {len(text) // 1024} KB -> {out}")


if __name__ == "__main__":
    main()
