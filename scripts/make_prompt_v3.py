"""Creates prompts/answer_v3.yaml from answer_v2.yaml: same prompt plus a citation budget (at most 4, most direct).
Operates on the raw file, so accents and line endings are preserved.
Usage: $env:PYTHONPATH="src"; uv run python scripts/make_prompt_v3.py"""
import sys
from pathlib import Path

RULE = "Cite au plus 4 sources, les plus directes ; ne cite pas une source que tu n'utilises pas dans la réponse."


def make_v3(text: str) -> str:
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    at = [i for i, line in enumerate(lines) if "Citations autoris" in line]
    assert len(at) == 1, "rule 4 (« Citations autorisées ») not found exactly once"
    line = lines[at[0]]
    lines.insert(at[0] + 1, line[: len(line) - len(line.lstrip())] + RULE)  # continuation of rule 4, same indent
    out = nl.join(lines)
    assert out.count("version: v2") == 1, "version line not found"
    return out.replace("version: v2", "version: v3")


def main():
    src, dst = Path("prompts/answer_v2.yaml"), Path("prompts/answer_v3.yaml")
    if dst.exists() and "--force" not in sys.argv:
        sys.exit(f"{dst} exists (use --force to overwrite)")
    dst.write_bytes(make_v3(src.read_bytes().decode("utf-8")).encode("utf-8"))
    print(f"written {dst}")


if __name__ == "__main__":
    main()
