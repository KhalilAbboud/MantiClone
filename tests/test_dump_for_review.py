"""The review dump contains the code, not the secrets, and skips what must not leave the machine."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("dump_for_review", Path(__file__).resolve().parents[1] / "scripts" / "dump_for_review.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_redaction_keeps_code_and_hides_secrets():
    assert mod.redact("DATABASE_URL=postgresql://manticlone:p3z8afk2jv@localhost:5432/x", ".py") == \
        "DATABASE_URL=postgresql://manticlone:[REDACTED]@localhost:5432/x"
    assert mod.redact('SECRET = "protocol-test-secret-0123456789"', ".py") == 'SECRET = "[REDACTED]"'
    assert mod.redact("secret = secret_from_env()", ".py") == "secret = secret_from_env()"  # code, not a literal
    assert mod.redact('os.environ.get("MCP_SECRET", "")', ".py") == 'os.environ.get("MCP_SECRET", "")'
    assert mod.redact("      POSTGRES_PASSWORD: hunter2hunter2", ".yml") == "      POSTGRES_PASSWORD: [REDACTED]"
    assert mod.redact("      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}", ".yml") == "      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}"


def test_dump_selects_groups_and_skips(tmp_path):
    files = {"src/MantiClone/agent/graph.py": "x = 1\n", "src/MantiClone/retrieval/search.py": "y = 2\n",
             "tests/test_a.py": "def test_a(): pass\n", "app.py": "import streamlit\n",
             "docker-compose.yml": "services:\n  db:\n    environment:\n      POSTGRES_PASSWORD: hunter2hunter2\n",
             ".env": "MCP_SECRET=abcdefghijklmnopqrstuvwxyz\n", "uv.lock": "lock\n", "data/users.json": "{}",
             ".venv/lib/x.py": "no", "models/m.py": "no", "eval/results/r.md": "no", "eval/heldout2_set.jsonl": '{"id": "H21"}\n',
             "eval/other.jsonl": "no", "x.egg-info/PKG.md": "no"}
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    written = mod.dump(tmp_path, tmp_path / "review_dump")
    all_text = "".join((tmp_path / "review_dump" / f).read_text(encoding="utf-8") for f in written)
    for kept in ("graph.py", "search.py", "test_a.py", "app.py", "docker-compose.yml", "heldout2_set.jsonl"):
        assert kept in all_text
    for skipped in ("MCP_SECRET", "lock", "users.json", ".venv", "models/m.py", "r.md", "other.jsonl", "PKG.md", "hunter2hunter2"):
        assert skipped not in all_text
    assert [f.split("_", 1)[1].rsplit(".", 1)[0] for f in written] == ["agent_mcp_ingest", "retrieval_generation_eval", "tests", "rest"]
    assert "agent_mcp_ingest" in (tmp_path / "review_dump" / "manifest.txt").read_text(encoding="utf-8")


def test_big_parts_are_split_without_cutting_a_file(tmp_path):
    for i in range(6):
        p = tmp_path / "tests" / f"t{i}.py"
        p.parent.mkdir(exist_ok=True)
        p.write_text("\n".join(f"line{j}" for j in range(40)), encoding="utf-8")
    written = mod.dump(tmp_path, tmp_path / "review_dump", limit=900)
    assert len(written) > 1
    for f in written:
        text = (tmp_path / "review_dump" / f).read_text(encoding="utf-8")
        assert text.count("=== ") == sum(1 for l in text.splitlines() if l.startswith("=== ")) and "line39" in text
