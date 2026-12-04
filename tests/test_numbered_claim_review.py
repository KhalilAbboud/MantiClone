"""Regressions for the live Step 5 review-contract failures, without model/network calls."""
import json

import pytest

from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.claim_review import (
    MAX_REVIEW_UNITS, ReviewContractError, UnitReview, UnitVerdict, make_claim_judge, review_units,
)
from MantiClone.generation.judge import JudgeFailed
from MantiClone.retrieval.scope import route_documents

from test_claim_review_v3 import Client, DOC, PROMPT, USER, ans, ev

Q = 'How many Fibre Channel ports does the Brocade G620 support?'
PORT_DRAFT = 'The Brocade G620 provides 48 Fibre Channel SFP+ ports (supporting 4\u2011, 8\u2011, 16\u2011, or 32\u2011Gbps) and an additional 4 QSFP ports for 32\u2011Gbps connections.'
SOURCE = DOC + '/p20-s1'


def review(*ids, missing=(), verdict='supported', sources=None):
    return UnitReview(units=[UnitVerdict(unit_id=i, verdict=verdict, sources=[SOURCE] if sources is None else sources,
                                      reason='Check all technical details.') for i in ids], missing=list(missing))


def test_numeric_qualifications_are_included_without_model_copying_them():
    draft = ans(PORT_DRAFT)
    client = Client(review(1, missing=['total logical port count']))
    result = make_claim_judge(client, 'judge', PROMPT)(Q, draft, [ev()])
    assert result.claims[0].claim == PORT_DRAFT
    assert result.missing == ['total logical port count']
    payload = json.loads(client.calls[0]['messages'][1]['content'].split('\n\nCITED SOURCES')[0])
    assert payload['answer_units'] == [{'unit_id': 1, 'text': PORT_DRAFT}]
    assert 'claim' not in client.calls[0]['format']['$defs']['UnitVerdict']['properties']


@pytest.mark.parametrize('answer', [
    'Temperature: 40 C. Humidity: 10 to 90 percent.',
    '**Requirements**\n- Input: 100.5 VAC.\n- Humidity: 10 to 90 percent.\n',
    '# LEDs\n\n| Name | Quantity |\n|---|---|\n| System | 1 |\n| Port | 64 |\n\n',
    '\n'.join('Requirement %d: value %d.' % (i, 100+i) for i in range(70)),
    '### Temperature: 40 C.\n\n',
])
def test_review_units_retain_entire_draft(answer):
    units = review_units(answer)
    assert 1 <= len(units) <= MAX_REVIEW_UNITS
    assert ''.join(units) == answer
    assert all(u.strip() for u in units)


def test_table_header_and_separator_are_context_not_separate_reviews():
    text = '| Name | Count |\n|---|---|\n| System | 1 |\n| Port | 64 |'
    units = review_units(text)
    assert len(units) == 2 and units[0].startswith('| Name | Count |')
    assert '| System | 1 |' in units[0] and units[1] == '| Port | 64 |'


@pytest.mark.parametrize('ids', [(1,), (1,1), (1,3), (1,2,3)])
def test_missing_duplicate_or_unknown_unit_ids_rejected(ids):
    with pytest.raises(ReviewContractError, match='every answer unit'):
        make_claim_judge(Client(review(*ids)), 'judge', PROMPT)(Q, ans('Temperature: 40 C.\nHumidity: 90 percent.'), [ev()])


def test_out_of_order_verdicts_reconstructed_in_draft_order():
    text = 'Temperature: 40 C.\nHumidity: 90 percent.'
    r = make_claim_judge(Client(review(2,1)), 'judge', PROMPT)(Q, ans(text), [ev()])
    assert ''.join(c.claim for c in r.claims) == text


@pytest.mark.parametrize('sources', [[], ['SAN-MAN-001/p20-s1']])
def test_numbered_protocol_does_not_weaken_source_validation(sources):
    with pytest.raises(ReviewContractError):
        make_claim_judge(Client(review(1, sources=sources)), 'judge', PROMPT)(Q, ans(), [ev()])


class SequenceClient(Client):
    def __init__(self, responses):
        super().__init__(None)
        self.responses = list(responses)
    def chat(self, **kw):
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            self.calls.append(kw)
            raise value
        self.review = value
        return super().chat(**kw)


def run_flow(drafts, responses, **cfg):
    client = SequenceClient(responses)
    synth_calls = []
    def synth(question, evidence, obs, feedback):
        synth_calls.append(feedback)
        return drafts.pop(0)
    graph = build_graph(Deps(lambda q, g, **kw: [ev()], synth, document_router=route_documents,
                            claim_judge=make_claim_judge(client, 'judge', PROMPT)), AgentConfig(strict_output=True, **cfg))
    return run_agent(graph, Q, USER), client, synth_calls


def test_malformed_review_is_retried_once_without_resynthesizing():
    out, client, synthesis = run_flow([ans()], [review(2), review(1)])
    assert out['final'].status == 'answered' and out['llm_calls'] == 3
    assert len(synthesis) == 1 and out['retries'] == 0 and len(client.calls) == 2
    assert len(out['review_errors']) == 1
    assert 'previous review failed the output contract' in client.calls[1]['messages'][0]['content']
    assert client.calls[0]['messages'][1] == client.calls[1]['messages'][1]


def test_second_invalid_review_fails_closed():
    out, client, synthesis = run_flow([ans()], [review(2), review(2)])
    assert out['final'].status == 'failed' and len(client.calls) == 2 and len(synthesis) == 1
    assert not out['final'].citations and len(out['review_errors']) == 2


def test_no_extra_review_when_budget_exhausted():
    out, client, synthesis = run_flow([ans()], [review(2)], max_llm_calls=2)
    assert out['final'].status == 'failed' and len(client.calls) == 1 and out['llm_calls'] == 2


def test_transport_failure_not_retried_by_review_contract_logic():
    out, client, synthesis = run_flow([ans()], [RuntimeError('provider unavailable')])
    assert out['final'].status == 'failed' and len(client.calls) == 1
    assert not out['review_errors']


def test_one_review_repair_and_one_answer_correction_within_global_limit():
    wrong, right = ans(PORT_DRAFT), ans('The switch supports 64 logical FC ports.')
    out, client, synthesis = run_flow([wrong, right], [review(2), review(1, missing=['total logical port count']), review(1)])
    assert out['final'].answer == right.answer and out['llm_calls'] == 5 and out['retries'] == 1
    assert len(client.calls) == 3 and len(synthesis) == 2
    assert 'total logical port count' in synthesis[1]


def test_review_contract_repair_cannot_repeat_after_answer_correction():
    out, client, synthesis = run_flow([ans(), ans()], [review(2), review(1, missing=['total']), review(2)])
    assert out['final'].status == 'failed' and len(client.calls) == 3 and out['llm_calls'] == 5
    assert len(out['review_errors']) == 2
