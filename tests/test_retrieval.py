import os
from pathlib import Path

import numpy as np
import pytest

from MantiClone.retrieval.metrics import first_gold_rank, hit_at_k, mrr_at_k, recall_at_k
from MantiClone.retrieval.search import build_tsquery, rrf


def test_metrics():
    ranked, gold = ["a", "b", "c", "d"], {"c", "z"}
    assert recall_at_k(ranked, gold, 5) == 0.5
    assert recall_at_k(ranked, gold, 2) == 0.0
    assert hit_at_k(ranked, gold, 3) == 1.0
    assert mrr_at_k(ranked, gold, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(ranked, gold, 2) == 0.0
    assert first_gold_rank(ranked, gold) == 3 and first_gold_rank(["a"], gold) is None


def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "c", "a"]])[0] == "b"
    assert set(rrf([["a"], ["b"]])) == {"a", "b"}


def test_tsquery_strips_accents_and_stopwords_but_keeps_codes():
    assert build_tsquery("Quelle alerte touche la capacité ?") == "alerte | touche | capacite"
    assert "al-01" in build_tsquery("Quel est le sens de AL-01 ?").split(" | ")
    assert build_tsquery("Que est le ?") is None


def test_gold_ids_exist_in_database():
    """Every gold id in qa_set.jsonl must be a real element, or the metrics are meaningless."""
    import json

    import psycopg
    from dotenv import load_dotenv

    from MantiClone.ingest.load import connect

    load_dotenv()
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        conn = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    with conn:
        have = {r[0] for r in conn.execute("SELECT element_id FROM elements")}
    qa = [json.loads(l) for l in Path("eval/qa_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    missing = {g for q in qa for g in q["gold"]} - have
    if not have:
        pytest.skip("nothing loaded yet")
    assert not missing, f"gold ids not in DB: {sorted(missing)}"


def test_rerank_orders_by_score_and_drops_unreadable_candidates():
    from MantiClone.retrieval.rerank import rerank

    texts = {"a": "x", "b": "xxxx", "c": "xx"}  # "z" has no readable text (e.g. ACL-filtered)
    score = lambda q, ps: [float(len(p)) for p in ps]  # noqa: E731
    assert rerank("q", ["a", "z", "b", "c"], texts, score, top_n=2) == ["b", "c"]
    assert rerank("q", ["z"], texts, score) == []


def test_fulltext_sees_figure_descriptions():
    """Needs db/init/003 applied: a word that exists only in a figure description must be searchable."""
    import psycopg
    from dotenv import load_dotenv

    from MantiClone.ingest.load import connect
    from MantiClone.retrieval.search import fulltext

    load_dotenv()
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        conn = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    try:
        row = conn.execute("SELECT element_id FROM elements WHERE modality='figure' LIMIT 1").fetchone()
        if not row:
            pytest.skip("no figure loaded")
        conn.execute("UPDATE elements SET meta = meta || '{\"vlm_description\": \"zzuniquetoken\"}' "
                     "WHERE element_id=%s", (row[0],))
        assert row[0] in fulltext(conn, "zzuniquetoken")
    finally:
        conn.rollback()
        conn.close()
