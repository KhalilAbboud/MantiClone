"""Offline scoring and checkpoint tests; no provider, model, DB or graph dependency."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

spec = importlib.util.spec_from_file_location('paired_multiagent', Path(__file__).resolve().parents[1]/'eval/paired_multiagent.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Citation:
    def __init__(self, doc=m.S, page=5, eid='AL-01'):
        self.document_id, self.page, self.element_id = doc, page, eid
    def model_dump(self):
        return vars(self)


def example(case_id='P01', backend='multiagent', **changes):
    case, = m.selected_cases([case_id])
    _, _, _, expected, docs, intent, ticket = case
    call_count = 3 if docs else 0 if case_id in ('P07', 'P08') else 1
    citations = [Citation(doc) for doc in docs] if expected == 'answered' else []
    evidence = [NS(**vars(c), text='synthetic excerpt') for c in citations]
    out = dict(final=NS(status=expected, citations=citations, answer='synthetic answer', clarification_question=None),
               document_ids=list(docs), evidence=evidence, shown_evidence=evidence, llm_calls=call_count)
    if backend == 'multiagent' and intent:
        out.update(semantic_intent=intent, semantic_elapsed_s=2)
    out.update(changes)
    calls = [{'model': m.MODEL, 'seconds': 1, 'usage': {'prompt_tokens': 10, 'completion_tokens': 20}} for _ in range(call_count)]
    if backend == 'multiagent' and call_count:
        calls[0]['model'] = m.ROUTER
    return m.measured_row(case, backend, out, calls, ticket, 12, 2)


@pytest.mark.parametrize('cid', [c[0] for c in m.CASES])
def test_expected_behavior(cid):
    row, review = example(cid)
    assert row['auto_pass']
    assert row['processing_seconds'] == 10
    assert review['human_factual_accuracy'] is None
    assert 'answer' not in row and 'question' not in row and 'cited_evidence' not in row


def test_wrong_scope():
    row, _ = example(document_ids=[m.B])
    assert row['checks']['scope'] is False and not row['auto_pass']


def test_wrong_page():
    row, _ = example(shown_evidence=[NS(document_id=m.S, element_id='AL-01', page=4, text='wrong page')])
    assert row['checks']['citation_structure'] is False and not row['auto_pass']


def test_cross_document_evidence():
    row, _ = example(evidence=[NS(document_id=m.B)])
    assert row['checks']['evidence_scope'] is False and not row['auto_pass']


def test_wrong_intent():
    row, _ = example(semantic_intent='lookup')
    assert not row['checks']['intent'] and not row['auto_pass']


def test_guard_extra_calls():
    row, _ = example('P07', llm_calls=1)
    assert not row['checks']['guard'] and not row['auto_pass']


def test_call_budget():
    row, _ = example(llm_calls=7)
    assert not row['checks']['call_budget'] and not row['auto_pass']


def test_matched_cases_only():
    a, _ = example(backend='groq')
    b, _ = example()
    c, _ = example('P04')
    summary = m.summarize([a, b, c], ['P01', 'P04'])
    assert not summary['complete'] and summary['completed_pairs'] == 1
    assert summary['backends']['multiagent']['n'] == 1
    assert summary['backends']['groq']['intent_n'] == 0
    assert summary['backends']['multiagent']['usage_by_model'][m.ROUTER]['calls'] == 1


def test_duplicate_rejected():
    row, _ = example()
    with pytest.raises(ValueError, match='duplicate'):
        m.summarize([row, row], ['P01'])


def test_unknown_case_rejected():
    with pytest.raises(ValueError):
        m.selected_cases(['NO'])
    row, _ = example()
    with pytest.raises(ValueError):
        m.summarize([row], ['P04'])


def test_roundtrip(tmp_path):
    row, review = example()
    p = tmp_path/'rows.jsonl'
    m.append(p, row)
    assert m.read_rows(p) == [row]
    m.save_json(tmp_path/'review.json', review)
    assert (tmp_path/'review.json').exists()
    assert m.read_rows(tmp_path/'missing.jsonl') == []


def test_preview(capsys):
    assert m.main(['--case', 'P01']) == 0
    assert '2 paired graph runs; no provider requests' in capsys.readouterr().out
