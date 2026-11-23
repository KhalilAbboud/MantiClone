import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from MantiClone.agent import deps, runtime
from MantiClone.agent.deps import make_retrieve_fn
from MantiClone.ingest import clip_index, rebuild
from MantiClone.retrieval import clip
from MantiClone.retrieval.search import image_keys

ROOT = Path(__file__).parent.parent
E0, E1 = np.eye(512, dtype=np.float32)[0], np.eye(512, dtype=np.float32)[1]
ONES, NEG = np.ones(384, dtype=np.float32), -np.ones(384, dtype=np.float32)
COLORS = {"FIG-A": "red", "FIG-B": "blue"}


# ---- the two CLIP encoders (fake sentence-transformers: the real models download from Hugging Face) --------------------
@pytest.fixture
def fake_st(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, name):
            seen["model"] = name

        def encode(self, items, **kw):
            seen.update(items=items, kw=kw)
            return np.ones((len(items), 512), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Fake))
    return seen


def test_image_encoder_feeds_rgb_pictures_to_the_image_model_normalised(fake_st, tmp_path):
    import io
    buf = io.BytesIO()
    Image.new("L", (30, 20), 128).save(buf, "PNG")  # greyscale in, RGB out
    out = clip.image_encoder()([buf.getvalue()])
    assert fake_st["model"] == "clip-ViT-B-32" and out.shape == (1, 512)
    assert [(p.mode, p.size) for p in fake_st["items"]] == [("RGB", (30, 20))]
    assert fake_st["kw"] == {"normalize_embeddings": True, "convert_to_numpy": True}


def test_text_encoder_uses_the_multilingual_model_normalised(fake_st):
    out = clip.text_encoder()(("schéma des fabrics",))
    assert fake_st["model"] == "sentence-transformers/clip-ViT-B-32-multilingual-v1" and out.shape == (1, 512)
    assert fake_st["items"] == ["schéma des fabrics"] and fake_st["kw"]["normalize_embeddings"] is True


# ---- database fixtures (the dedicated test database, rolled back) ---------------------------------------------------------
@pytest.fixture
def db(test_db_url, tmp_path):
    import psycopg
    from pgvector.psycopg import register_vector
    conn = psycopg.connect(test_db_url)
    register_vector(conn)
    conn.execute("DELETE FROM documents")  # inside this transaction only our rows exist; rolled back at the end
    conn.execute("INSERT INTO documents (document_id, revision, sha256) VALUES ('DOC-C', '1', 'x')")

    def add(eid, page, modality, text, emb, color=None):
        path = None
        if color:
            path = tmp_path / f"{eid}.png"
            Image.new("RGB", (40, 40), color).save(path)
        pk = conn.execute("INSERT INTO elements (document_id, revision, element_id, page, modality, text, image_path, acl_groups) "
                          "VALUES ('DOC-C', '1', %s, %s, %s, %s, %s, '{maintenance}') RETURNING id",
                          (eid, page, modality, text, str(path) if path else None)).fetchone()[0]
        conn.execute("INSERT INTO text_embeddings (element_pk, embedding) VALUES (%s, %s)", (pk, emb))
        return pk

    conn.add = add
    yield conn
    conn.rollback()
    conn.close()


def put_image_vector(conn, eid, vec):
    conn.execute("INSERT INTO image_embeddings (element_pk, embedding) SELECT id, %s FROM elements WHERE element_id=%s", (vec, eid))


# ---- image_keys ---------------------------------------------------------------------------------------------------------------
def test_image_keys_ranks_figures_by_similarity_to_the_question_vector(db):
    db.add("T-1", 2, "text", "zoning", ONES)
    db.add("FIG-A", 9, "figure", "FIG-A", NEG, "red")
    db.add("FIG-B", 10, "figure", "FIG-B", NEG, "blue")
    put_image_vector(db, "FIG-A", E0)
    put_image_vector(db, "FIG-B", E1)
    assert image_keys(db, E0, 10, ["maintenance"]) == [("DOC-C", "FIG-A"), ("DOC-C", "FIG-B")]  # T-1 has no picture
    assert image_keys(db, E1, 10, ["maintenance"]) == [("DOC-C", "FIG-B"), ("DOC-C", "FIG-A")]
    assert image_keys(db, E0, 1, ["maintenance"]) == [("DOC-C", "FIG-A")]


def test_image_search_respects_the_users_groups(db):
    db.add("FIG-A", 9, "figure", "FIG-A", NEG, "red")
    put_image_vector(db, "FIG-A", E0)
    assert image_keys(db, E0, 10, ["visiteur"]) == [] and image_keys(db, E0, 10, []) == []


# ---- the indexing step ---------------------------------------------------------------------------------------------------------
class Encoder:
    def __init__(self, dim=512, axis=0):
        self.calls, self.dim, self.axis = [], dim, axis

    def __call__(self, images):
        self.calls.append(len(images))
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        out[:, self.axis] = 1.0
        return out


def stored(conn, eid):
    return conn.execute("SELECT i.embedding IS NOT NULL, e.meta->>'clip_key' FROM elements e "
                        "LEFT JOIN image_embeddings i ON i.element_pk = e.id WHERE e.element_id=%s", (eid,)).fetchone()


def test_index_step_encodes_every_figure_once_and_remembers_it(db):
    db.add("T-1", 2, "text", "t", ONES)
    db.add("FIG-A", 9, "figure", "FIG-A", NEG, "red")
    db.add("FIG-B", 10, "figure", "FIG-B", NEG, "blue")
    enc = Encoder()
    assert clip_index.run(db, enc, "clip-test") == {"encoded": 2, "skipped": 0}
    ok, key = stored(db, "FIG-A")
    assert ok and key.endswith(".clip_test") and stored(db, "T-1") == (False, None)
    assert clip_index.run(db, enc, "clip-test") == {"encoded": 0, "skipped": 2} and enc.calls == [1, 1]  # nothing redone
    other = Encoder(axis=1)
    assert clip_index.run(db, other, "other-engine") == {"encoded": 2, "skipped": 0}  # another model: encoded again (upsert)
    assert db.execute("SELECT (embedding::real[])[1], (embedding::real[])[2] FROM image_embeddings i JOIN elements e "
                      "ON e.id = i.element_pk WHERE e.element_id='FIG-A'").fetchone() == (0.0, 1.0)  # the new vector replaced the old
    db.execute("DELETE FROM image_embeddings")  # a rebuild that dropped the vectors but kept the metadata
    assert clip_index.run(db, enc, "other-engine") == {"encoded": 2, "skipped": 0}


def test_a_changed_picture_is_encoded_again(db, tmp_path):
    db.add("FIG-A", 9, "figure", "FIG-A", NEG, "red")
    enc = Encoder()
    clip_index.run(db, enc, "e")
    Image.new("RGB", (40, 40), "green").save(tmp_path / "FIG-A.png")
    assert clip_index.run(db, enc, "e")["encoded"] == 1


def test_a_wrong_vector_size_is_a_clear_error_not_a_database_error(db):
    db.add("FIG-A", 9, "figure", "FIG-A", NEG, "red")
    with pytest.raises(ValueError, match=r"\(384,\).*\(512,\)"):
        clip_index.run(db, Encoder(dim=384), "e")


# ---- retrieval: CLIP as a third ranked list ------------------------------------------------------------------------------------
def corpus(db):
    db.add("T-1", 2, "text", "zoning et masking des fabrics", ONES)
    for i in range(8):
        db.add(f"F-{i}", 3, "text", f"filler {i}", ONES)
    db.add("FIG-A", 9, "figure", "FIG-A schema", NEG, "red")
    db.add("FIG-B", 10, "figure", "FIG-B schema", NEG, "blue")
    put_image_vector(db, "FIG-A", E0)
    put_image_vector(db, "FIG-B", E1)


def test_clip_brings_a_figure_into_the_evidence_that_text_search_ranks_last(db):
    corpus(db)
    embed = lambda texts: np.tile(ONES, (len(texts), 1))
    clip_text = lambda texts: np.tile(E0, (len(texts), 1))  # the question "looks like" FIG-A
    ids = lambda ev: {e.element_id for e in ev}
    without = make_retrieve_fn(db, embed)("zoning", ["maintenance"])
    with_clip = make_retrieve_fn(db, embed, clip_text=clip_text)("zoning", ["maintenance"])
    assert "FIG-A" not in ids(without) and "FIG-A" in ids(with_clip)
    assert make_retrieve_fn(db, embed, clip_text=clip_text)("zoning", ["visiteur"]) == []  # the ACL still applies


def test_the_image_list_is_searched_with_the_callers_groups_and_the_question(db, monkeypatch):
    corpus(db)
    seen = []
    monkeypatch.setattr(deps, "image_keys", lambda conn, vec, k, groups: seen.append((vec[0], k, groups)) or [])
    make_retrieve_fn(db, lambda t: np.tile(ONES, (len(t), 1)), clip_text=lambda t: np.tile(E1 * 0 + 7, (len(t), 1)))("zoning", ["reseau"])
    assert seen == [(7.0, 10, ["reseau"])]


# ---- the agent: image search stays off until measured ----------------------------------------------------------------------------
@pytest.fixture
def wiring(monkeypatch):
    calls = []
    monkeypatch.chdir(ROOT)
    for var in ("MAINTIDOC_CLIP", "ANSWER_PROMPT", "VLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(runtime, "make_client", lambda backend="ollama": (object(), "fake-model"))
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "text_encoder", lambda: "CLIP-TEXT")
    monkeypatch.setattr(runtime, "make_fetch_tickets_fn", lambda: (lambda eq, user: []))
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda conn, emb, **kw: calls.append(kw) or (lambda q, g: []))
    return calls, monkeypatch


def test_image_search_is_off_by_default_on_with_the_env_switch_and_the_argument_wins(wiring):
    calls, monkeypatch = wiring
    runtime.build_agent(None)
    monkeypatch.setenv("MAINTIDOC_CLIP", "1")
    runtime.build_agent(None)
    runtime.build_agent(None, clip=False)
    monkeypatch.delenv("MAINTIDOC_CLIP")
    runtime.build_agent(None, clip=True)
    assert calls == [{}, {"clip_text": "CLIP-TEXT"}, {}, {"clip_text": "CLIP-TEXT"}]


# ---- rebuild wiring --------------------------------------------------------------------------------------------------------------
@pytest.fixture
def wired(monkeypatch, tmp_path):
    calls = []
    conn = SimpleNamespace(execute=lambda *a, **k: SimpleNamespace(fetchall=lambda: [], fetchone=lambda: (0,)), commit=lambda: None)
    monkeypatch.setattr(rebuild, "connect", lambda: contextlib.nullcontext(conn))
    monkeypatch.setattr(rebuild, "apply_migrations", lambda *a, **k: ["x.sql"])
    monkeypatch.setattr(rebuild, "load_pdf", lambda *a, **k: "unchanged")
    monkeypatch.setattr(rebuild, "pick_document", lambda *a, **k: ("D", "1", "abc" * 22))
    monkeypatch.setattr(rebuild, "verify_index", lambda *a, **k: {"elements": 1, "text_embeddings": 1, "figures": 1,
                                                                    "described_figures": 0, "documents": 1})
    monkeypatch.setattr(rebuild, "check_counts", lambda c: None)
    monkeypatch.setattr(rebuild, "clip_run", lambda c, fn, engine="", commit=False: calls.append((c, fn, engine, commit)) or
                        {"encoded": 5, "skipped": 0})
    monkeypatch.setattr(rebuild, "image_encoder", lambda: "REAL-ENCODER")
    pdf = tmp_path / "m.pdf"
    pdf.write_bytes(b"x")
    return calls, conn, pdf


def test_rebuild_encodes_figures_when_asked_and_commits(wired):
    calls, conn, pdf = wired
    fn = lambda imgs: None
    res = rebuild.rebuild(pdf_path=pdf, run_vlm=False, run_clip=True, clip_fn=fn, embedder=lambda t: None)
    assert calls == [(conn, fn, "custom", True)] and res["clip"] == {"encoded": 5, "skipped": 0}
    calls.clear()
    rebuild.rebuild(pdf_path=pdf, run_vlm=False, run_clip=True, embedder=lambda t: None)
    assert calls == [(conn, "REAL-ENCODER", "clip-ViT-B-32", True)]  # the real model's name keys the cache


def test_rebuild_skips_clip_unless_asked_and_the_command_line_asks_by_default(wired, monkeypatch):
    calls, _, pdf = wired
    res = rebuild.rebuild(pdf_path=pdf, run_vlm=False, embedder=lambda t: None)
    assert calls == [] and res["clip"] == {"encoded": 0, "skipped": 0}
    seen = []
    monkeypatch.setattr(rebuild, "rebuild", lambda **kw: seen.append(kw))
    rebuild.main([])
    rebuild.main(["--no-clip"])
    assert [kw["run_clip"] for kw in seen] == [True, False]


# ---- the retrieval eval gets the two CLIP rows ------------------------------------------------------------------------------------
def load_eval():
    spec = importlib.util.spec_from_file_location("run_retrieval_eval", ROOT / "eval" / "run_retrieval_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_eval_adds_clip_rows_only_when_asked(db, tmp_path, capsys):
    corpus(db)
    qa = tmp_path / "qa.jsonl"
    qa.write_text('{"id": "Q1", "question": "zoning", "gold": ["FIG-A"]}\n', encoding="utf-8")
    ev = load_eval()
    embed = lambda texts: np.tile(ONES, (len(texts), 1))
    plain = ev.run(db, embed, None, qa_path=qa)
    assert list(plain) == ["dense", "fulltext", "rrf"]
    both = ev.run(db, embed, None, qa_path=qa, clip_text=lambda texts: np.tile(E0, (len(texts), 1)))
    assert list(both) == ["dense", "fulltext", "rrf", "clip", "rrf+clip"]
    assert both["clip"]["Q1"][0] == "FIG-A" and both["rrf+clip"]["Q1"].index("FIG-A") < both["rrf"]["Q1"].index("FIG-A")
    assert "evid+clip" in capsys.readouterr().out
