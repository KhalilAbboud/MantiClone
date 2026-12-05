"""CLIP retrieval is a reference search, not proof of an asset's identity."""
from __future__ import annotations

import importlib.util
import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from MantiClone.retrieval import clip_photo as cp
from MantiClone.retrieval.clip import DIM, IMAGE_MODEL, image_key
from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.scope import PRIMARY, SECONDARY, route_documents
from MantiClone.retrieval.visual_match import VisualMatch
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.schema import AnswerOut, Citation, ProposedTicket
from MantiClone.generation.synthesize import build_messages

ROOT = Path(__file__).resolve().parents[1]
USER = {"id": "tech-1", "groups": ["maintenance"]}
VECTOR = np.eye(1, DIM, dtype=np.float32)


def picture(kind=0):
    im = Image.new("RGB", (200, 160), "white")
    d = ImageDraw.Draw(im)
    if kind == 0:
        d.rectangle((20, 40, 180, 120), outline="black", width=4)
        for x in range(40, 160, 20):
            d.rectangle((x, 65, x+10, 95), fill="black")
    else:
        d.ellipse((25, 25, 175, 135), outline="black", width=6)
        d.line((30, 130, 170, 30), width=5, fill="black")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def make_figure(tmp_path, *, eid="FIG-01", doc=PRIMARY, kind=0, score=.96, rev="1", engine=IMAGE_MODEL):
    p = tmp_path / f"{doc}-{eid}.png"
    data = picture(kind)
    p.write_bytes(data)
    return (eid, doc, rev, 46, "figure", "Front mounting brackets", {"clip_key": image_key(data, engine)}, str(p), [], score)


def context(doc=PRIMARY, rev="1", page=46, modality="text"):
    return ("p46-s1", doc, rev, page, modality, "The screws secure the mounting brackets.", {}, None, [])


class Conn:
    def __init__(self, rows=(), counts=(2, 2), nearby=()):
        self.rows, self.counts, self.nearby, self.calls = list(rows), counts, list(nearby), []
    def execute(self, sql, params):
        self.calls.append((sql, params))
        if sql.startswith("SELECT count(*)"):
            return SimpleNamespace(fetchone=lambda: self.counts)
        if "AS similarity" in sql:
            return SimpleNamespace(fetchall=lambda: self.rows)
        return SimpleNamespace(fetchall=lambda: self.nearby)


@pytest.fixture
def rows(tmp_path):
    return [make_figure(tmp_path), make_figure(tmp_path, eid="FIG-02", kind=1, score=.75)]


def test_clip_lookup_filters_before_rank_and_fetches_only_same_page_context(rows):
    conn = Conn(rows, nearby=[context(), context(doc=SECONDARY), context(rev="2"), context(page=47), context(modality="figure")])
    seen = []
    match = cp.make_clip_photo_fn(conn, lambda images: seen.extend(images) or VECTOR)(picture(), USER["groups"], document_ids=[PRIMARY])
    assert match and match.method == "clip" and match.figure.element_id == "FIG-01" and match.score == .96
    assert [e.element_id for e in match.context] == ["p46-s1"] and seen == [picture()]
    for sql, params in conn.calls[:2]:
        assert "e.acl_groups && %s" in sql and "e.document_id = ANY(%s)" in sql
        assert [PRIMARY] in params[1:]
        assert cp.MODEL_KEY_PATTERN in params[1:] or params[0] == cp.MODEL_KEY_PATTERN
    assert "ORDER BY similarity DESC NULLS LAST" in conn.calls[1][0]
    assert conn.calls[2][1] == (PRIMARY, "1", 46, USER["groups"])


@pytest.mark.parametrize("groups,scope", [([], [PRIMARY]), (["maintenance"], [])])
def test_no_permission_or_empty_scope_never_encodes_or_queries(groups, scope):
    conn = Conn()
    assert cp.make_clip_photo_fn(conn, lambda _: pytest.fail("encoded"))(picture(), groups, document_ids=scope) is None
    assert not conn.calls


@pytest.mark.parametrize("counts", [(0, 0), (1, 1), (2, 1), (3, 0)])
def test_unready_index_does_not_load_encoder(counts):
    conn = Conn(counts=counts)
    assert cp.make_clip_photo_fn(conn, lambda _: pytest.fail("encoded"))(picture(), USER["groups"]) is None
    assert len(conn.calls) == 1


@pytest.mark.parametrize("scores", [(.84, .10), (.94, .92), (.95, .95), (float("nan"), .30), (.96, None), (1.2, .5), (.8, .9)])
def test_low_ambiguous_or_invalid_scores_never_identify_a_reference(rows, scores):
    adjusted = [(*r[:-1], score) for r, score in zip(rows, scores)]
    assert cp.make_clip_photo_fn(Conn(adjusted), lambda _: VECTOR)(picture(), USER["groups"]) is None


def test_stale_pixels_and_incompatible_keys_are_rejected(rows):
    Path(rows[0][7]).write_bytes(picture(1))
    assert cp.make_clip_photo_fn(Conn(rows), lambda _: VECTOR)(picture(), USER["groups"]) is None
    Path(rows[0][7]).write_bytes(picture())
    rows[0][6]["clip_key"] = image_key(picture(), "another-model")
    assert cp.make_clip_photo_fn(Conn(rows), lambda _: VECTOR)(picture(), USER["groups"]) is None


def test_wrong_manual_candidate_is_rejected_even_if_returned_by_sql(rows):
    wrong = list(rows[0]); wrong[1] = SECONDARY
    assert cp.make_clip_photo_fn(Conn([tuple(wrong), rows[1]]), lambda _: VECTOR)(picture(), USER["groups"], document_ids=[PRIMARY]) is None


@pytest.mark.parametrize("vec", [np.zeros((1, DIM)), np.full((1, DIM), np.nan), np.ones((1, 384)), np.ones(DIM)])
def test_invalid_query_vectors_fail_before_ranking(rows, vec):
    conn = Conn(rows)
    with pytest.raises(ValueError, match="CLIP query vector"):
        cp.make_clip_photo_fn(conn, lambda _: vec)(picture(), USER["groups"])
    assert len(conn.calls) == 1


def test_invalid_image_never_queries_index():
    conn = Conn()
    assert cp.make_clip_photo_fn(conn, lambda _: pytest.fail("encoded"))(b"bad", USER["groups"]) is None
    assert not conn.calls


def test_exact_match_precedes_clip_and_opt_out_preserves_7a(monkeypatch, rows):
    f = cp._evidence(rows[0][:-1], "exact")
    exact = VisualMatch(f, [], .99)
    calls = []
    monkeypatch.setattr(cp, "make_visual_match_fn", lambda c: lambda *a, **kw: exact)
    monkeypatch.setattr(cp, "make_clip_photo_fn", lambda c, enc: lambda *a, **kw: calls.append(kw))
    assert cp.make_photo_match_fn(None, clip_enabled=True)(picture(), USER["groups"], document_ids=[PRIMARY]) is exact
    assert cp.make_photo_match_fn(None)(picture(), USER["groups"]) is exact and calls == []
    monkeypatch.setattr(cp, "make_visual_match_fn", lambda c: lambda *a, **kw: None)
    cp.make_photo_match_fn(None, clip_enabled=True)(picture(), USER["groups"], document_ids=[PRIMARY])
    assert calls == [{"document_ids": [PRIMARY]}]


def test_graph_clip_result_is_only_a_partial_reference_no_ticket(rows):
    f = cp._evidence(rows[0][:-1], "clip")
    t = cp._evidence(context(), "same page")
    seen = []
    def synth(q, ev, obs, feedback):
        seen.append(obs)
        assert [e.element_id for e in ev][:2] == [f.element_id, t.element_id]
        return AnswerOut(status="answered", answer="The reference figure illustrates mounting brackets.",
                         citations=[Citation(document_id=PRIMARY, page=46, element_id=f.element_id)],
                         proposed_ticket=ProposedTicket(equipment_id="BROCADE-G620-01", title="Test", description="Test only"))
    g = build_graph(Deps(lambda *a, **kw: [], synth, document_router=route_documents,
                         match_photo=lambda *a, **kw: VisualMatch(f, [t], .96, method="clip")), AgentConfig(localize_replies=True))
    out = run_agent(g, "What is this photo?", USER, image=picture(), manual_id=PRIMARY)
    assert out["final"].status == "partial" and out["final"].proposed_ticket is None
    assert out["final"].uncertainties and "not confirmed" in out["final"].answer
    assert out["equipment_id"] is None and out["visual_match"]["method"] == "clip"
    assert seen[0]["visual_reference"]["confirmed"] is False and "matched_element" not in seen[0]
    assert out["llm_calls"] == 1


def test_clip_reference_prompt_is_conditional_and_text_only_unchanged():
    prompt = {"version": "v4", "system": "test"}
    plain = build_messages(prompt, "What is this?", [], None, None)[-1]["content"]
    visual = build_messages(prompt, "What is this?", [], {"match_method": "clip similarity"}, None)[-1]["content"]
    assert "not a verified image match" in visual and "do not propose a ticket" in visual
    assert "CLIP" not in plain


def test_runtime_photo_switch_is_independent_and_lazy(monkeypatch):
    from MantiClone.agent import runtime
    monkeypatch.delenv("MAINTIDOC_CLIP", raising=False)
    monkeypatch.delenv("MAINTIDOC_CLIP_PHOTO", raising=False)
    monkeypatch.setattr(runtime, "make_client", lambda **kw: (object(), "model"))
    monkeypatch.setattr(runtime, "load_prompt", lambda _: {"version": "v4", "system": "test"})
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "make_synthesize_fn", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "tesseract_ocr", lambda: (None, None))
    monkeypatch.setattr(runtime, "text_encoder", lambda: pytest.fail("text CLIP enabled"))
    calls = []
    monkeypatch.setattr(runtime, "make_photo_match_fn", lambda conn, **kw: calls.append(kw) or None)
    monkeypatch.setattr(runtime, "build_graph", lambda deps, cfg: deps)
    runtime.build_agent(None, judge=False, mcp=False, backend="groq")
    monkeypatch.setenv("MAINTIDOC_CLIP_PHOTO", "1")
    runtime.build_agent(None, judge=False, mcp=False, backend="groq")
    runtime.build_agent(None, judge=False, mcp=False, backend="groq", photo_clip=False)
    assert calls == [{"clip_enabled": False}, {"clip_enabled": True}, {"clip_enabled": False}]


def test_real_sql_clip_ranking_and_acl(isolated_index_conn, tmp_path):
    """No model download, no live database writes: real pgvector on isolated test DB."""
    from psycopg.types.json import Jsonb
    conn = isolated_index_conn
    for doc in [PRIMARY, SECONDARY]:
        conn.execute("INSERT INTO documents (document_id, revision, sha256) VALUES (%s,'1','test')", (doc,))
    first = make_figure(tmp_path, eid="FIG-01")
    second = make_figure(tmp_path, eid="FIG-02", kind=1)
    wrong = make_figure(tmp_path, doc=SECONDARY)
    hidden = make_figure(tmp_path, eid="FIG-03", kind=1)
    def add(row, group, axis):
        eid, doc, rev, page, mod, text, meta, path, _, _ = row
        pk = conn.execute("INSERT INTO elements (document_id,revision,element_id,page,modality,text,meta,image_path,acl_groups) "
                          "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                          (doc, rev, eid, page, mod, text, Jsonb(meta), path, [group])).fetchone()[0]
        vec = np.eye(1, DIM, k=axis, dtype=np.float32)[0]
        conn.execute("INSERT INTO image_embeddings (element_pk, embedding) VALUES (%s,%s)", (pk, vec))
    add(first, "maintenance", 0)
    add(second, "maintenance", 1)
    add(wrong, "maintenance", 0)  # equal score in other manual
    add(hidden, "secret", 0)  # equal score but forbidden
    lookup = cp.make_clip_photo_fn(conn, lambda _: VECTOR)
    result = lookup(picture(), USER["groups"], document_ids=[PRIMARY])
    assert result and result.figure.element_id == "FIG-01" and result.figure.document_id == PRIMARY
    assert lookup(picture(), USER["groups"], document_ids=[PRIMARY, SECONDARY]) is None  # ambiguity
    assert lookup(picture(), ["visitor"], document_ids=[PRIMARY]) is None
    conn.execute("UPDATE elements SET meta='{}' WHERE document_id=%s AND element_id='FIG-02'", (PRIMARY,))
    assert lookup(picture(), USER["groups"], document_ids=[PRIMARY]) is None  # incompatible index


def test_probe_reports_rejection_with_scores_without_claiming_identity(rows):
    adjusted = [(*r[:-1], score) for r, score in zip(rows, (.94, .93))]
    report = {"stale": "previous result"}
    assert cp.make_clip_photo_fn(Conn(adjusted), lambda _: VECTOR)(picture(), USER["groups"], diagnostics=report) is None
    assert report["decision"] == "low or ambiguous similarity"
    assert report["figures"] == report["compatible_vectors"] == 2
    assert [c["cosine"] for c in report["candidates"]] == [.94, .93] and "stale" not in report


def test_index_command_validates_coverage_and_never_commits_inside_transaction(monkeypatch):
    spec = importlib.util.spec_from_file_location("index_clip", ROOT / "scripts/index_clip.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    class Fake:
        after = [(PRIMARY, 31), (SECONDARY, 5)]
        def execute(self, sql):
            return SimpleNamespace(fetchall=lambda: self.after if "JOIN image_embeddings" in sql else
                                   [(PRIMARY, 414, 31), (SECONDARY, 61, 5)])
    conn = Fake(); calls = []
    monkeypatch.setattr(module, "run", lambda c, e, engine, commit: calls.append((c, e, engine, commit)) or {"encoded": 36, "skipped": 0})
    encode = object()
    result = module.index_figures(conn, encode)
    assert result["indexed_by_document"] == {PRIMARY: 31, SECONDARY: 5}
    assert calls == [(conn, encode, IMAGE_MODEL, False)]
    conn.after = [(PRIMARY, 31), (SECONDARY, 4)]
    with pytest.raises(RuntimeError, match="coverage mismatch"):
        module.index_figures(conn, encode)


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_index_never_stores_invalid_vectors(tmp_path, value):
    from MantiClone.ingest.clip_index import run
    row = make_figure(tmp_path)
    calls = []
    class Fake:
        def execute(self, sql, *args):
            calls.append(sql)
            return SimpleNamespace(fetchall=lambda: [(1, row[7], {}, False)])
    with pytest.raises(ValueError, match="non-finite or zero"):
        run(Fake(), lambda _: np.full((1, DIM), value, dtype=np.float32))
    assert len(calls) == 1 and calls[0].startswith("SELECT")
