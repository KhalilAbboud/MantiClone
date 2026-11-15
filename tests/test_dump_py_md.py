"""One markdown file with every Python file, secrets redacted, filters honoured."""
import importlib.util
import sys
from pathlib import Path

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("dump_py_md", scripts / "dump_py_md.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def make(tmp_path):
    files = {"src/a.py": "x = 1\n", "tests/test_a.py": "def test_a(): pass\n", "app.py": "import streamlit\n",
             "eval/run.py": 'URL = "postgresql://u:hunter2hunter2@h/db"\n', "notes.md": "skip me", ".venv/z.py": "no"}
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def test_all_python_in_one_markdown(tmp_path):
    make(tmp_path)
    text, n = mod.build(tmp_path, [], [])
    assert n == 4 and text.startswith("# Project code (4 Python files)")
    assert "## `src/a.py`" in text and "```python\nx = 1\n```" in text
    assert "hunter2hunter2" not in text and "[REDACTED]" in text
    assert "notes.md" not in text and ".venv" not in text


def test_only_and_skip(tmp_path):
    make(tmp_path)
    assert mod.build(tmp_path, ["src"], [])[1] == 1
    text, n = mod.build(tmp_path, [], ["tests", "eval"])
    assert n == 2 and "test_a.py" not in text and "run.py" not in text
