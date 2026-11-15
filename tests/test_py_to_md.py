import importlib.util
import re
from pathlib import Path

spec = importlib.util.spec_from_file_location("py_to_md", Path(__file__).parent.parent / "scripts" / "py_to_md.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_every_python_file_is_copied_verbatim_and_nothing_else(tmp_path):
    (tmp_path / "pkg").mkdir()
    a = 'URL = "postgresql://u:pw123456@h/x"\nX = r"[^:/@]+"\n'  # looks like a secret: must NOT be touched
    b = 'DOC = """\n```python\nx\n```\n"""\n'  # contains a markdown fence
    (tmp_path / "pkg" / "a.py").write_text(a)
    (tmp_path / "pkg" / "b.py").write_bytes(b.replace("\n", "\r\n").encode())
    (tmp_path / "pkg" / "notes.txt").write_text("not python")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("SKIPPED = 1")
    text, n = m.build(tmp_path)
    assert n == 2 and "SKIPPED" not in text and "not python" not in text
    assert a in text and "pw123456" in text and "[REDACTED]" not in text
    got = {p: c for p, _, c in re.findall(r"## `([^`]+)`\n\n(`{3,})python\n(.*?)\n\2\n", text, re.S)}
    assert got == {"pkg/a.py": a.rstrip("\n"), "pkg/b.py": b.rstrip("\n")}  # CRLF normalised, fence inside survives
