"""Live-review regressions: scope-safe aliases and explicit device capacity."""
import pytest

from MantiClone.generation.capacity_checks import capacity_errors
from MantiClone.generation.claim_review import ReviewContractError, make_claim_judge
from MantiClone.generation.output_checks import output_errors
from test_claim_review_v3 import Client, DOC, PROMPT, ans, ev, unit_verdict
from test_numbered_claim_review import SequenceClient, review, Q
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.retrieval.scope import route_documents
from test_claim_review_v3 import USER

RANGE = 'Dynamic Ports on Demand (Dynamic-POD) scaling from a base configuration of 24 ports to 64 ports (two 12-port SFP+ PODs and one 16-port QSFP POD).'
WRONG = 'The switch has 48 SFP+ ports and 4 QSFP ports, for a total of 52 Fibre Channel ports.'
RIGHT = 'The switch supports up to 64 Fibre Channel ports, scaling from 24 to 64 ports.'


def test_bare_source_resolves_to_exact_allowed_key():
    r = make_claim_judge(Client(unit_verdict(sources=['p20-s1'])), 'm', PROMPT)(Q, ans(), [ev()])
    assert r.claims[0].sources == [DOC + '/p20-s1']


@pytest.mark.parametrize('sources', [['p20-s2'], ['SAN-MAN-001/p20-s1'], ['p20-s1', 'UNKNOWN']])
def test_unknown_or_wrongly_qualified_source_is_rejected(sources):
    with pytest.raises(ReviewContractError):
        make_claim_judge(Client(unit_verdict(sources=sources)), 'm', PROMPT)(Q, ans(), [ev()])


def test_bare_source_ambiguous_between_cited_manuals_is_rejected():
    cited = [ev(), ev(doc='SAN-MAN-001')]
    with pytest.raises(ReviewContractError, match='ambiguous'):
        make_claim_judge(Client(unit_verdict(sources=['p20-s1'])), 'm', PROMPT)(Q, ans(evidence=cited), cited)


def test_qualified_source_still_works_across_manuals():
    cited = [ev(), ev(doc='SAN-MAN-001')]
    r = make_claim_judge(Client(unit_verdict(sources=[DOC+'/p20-s1'])), 'm', PROMPT)(Q, ans(evidence=cited), cited)
    assert r.claims[0].sources == [DOC+'/p20-s1']


def test_wrong_total_rejected_from_explicit_manual_range():
    shown = [ev(text=RANGE)]
    errors = output_errors(Q, ans(WRONG), shown)
    assert errors and '24 to 64 ports' in errors[0]
    assert not output_errors(Q, ans(RIGHT), shown)


def test_generalizes_to_different_device_and_unit():
    question = 'How many slots can the ZX100 accommodate?'
    e = ev(text='The enclosure scales from 4 slots to 12 slots.')
    assert capacity_errors(question, 'A total of 8 slots.', [e])
    assert not capacity_errors(question, 'Up to 12 slots.', [e])


@pytest.mark.parametrize('question', ['How many QSFP ports does the G620 support?', 'How many ports does each linecard support?', 'How many ports does the base configuration support?', 'What is the power consumption?'])
def test_component_and_qualified_questions_are_not_rejected(question):
    assert not capacity_errors(question, WRONG, [ev(text=RANGE)])


def test_ambiguous_ranges_or_manuals_not_used_as_ground_truth():
    assert not capacity_errors(Q, WRONG, [ev(text=RANGE), ev('p20-s2', 'The switch scales from 12 ports to 48 ports.')])
    assert not capacity_errors(Q, WRONG, [ev(text=RANGE), ev(doc='SAN-MAN-001')])
    assert not capacity_errors(Q, WRONG, [ev(text='The module scales from 24 ports to 64 ports per linecard.')])


def test_correct_connector_count_is_not_capacity_claim():
    assert not capacity_errors(Q, 'A total of 52 connectors, supporting up to 64 Fibre Channel ports.', [ev(text=RANGE)])


def test_wrong_total_cannot_reach_even_a_permissive_judge():
    e = ev(text=RANGE)
    drafts = [ans(WRONG), ans(RIGHT)]
    feedback = []
    def synth(q, evidence, obs, correction):
        feedback.append(correction)
        return drafts.pop(0)
    c = SequenceClient([review(1)])
    graph = build_graph(Deps(lambda q,g,**kw: [e], synth, document_router=route_documents,
                            claim_judge=make_claim_judge(c, 'm', PROMPT)), AgentConfig(strict_output=True))
    out = run_agent(graph, Q, USER)
    assert out['final'].answer == RIGHT and out['final'].status == 'answered'
    assert out['llm_calls'] == 3 and len(c.calls) == 1 and out['retries'] == 1
    assert '24 to 64 ports' in feedback[1]


def test_component_total_with_explicit_qualifier_not_mistaken_for_device_total():
    assert not capacity_errors(Q, 'Up to 48 ports using SFP+ connectors; up to 64 Fibre Channel ports overall.', [ev(text=RANGE)])


def test_repeated_conflicting_total_fails_closed_even_without_judge_call():
    e = ev(text=RANGE)
    c = SequenceClient([])
    graph = build_graph(Deps(lambda q,g,**kw: [e], lambda *args: ans(WRONG), document_router=route_documents,
                            claim_judge=make_claim_judge(c, 'm', PROMPT)), AgentConfig(strict_output=True))
    out = run_agent(graph, Q, USER)
    assert out['final'].status == 'failed' and not out['final'].citations
    assert not c.calls and out['llm_calls'] == 2 and out['retries'] == 1


def test_negated_incorrect_total_is_not_an_assertion():
    assert not capacity_errors(Q, 'Up to 64 Fibre Channel ports, not a total of 52 Fibre Channel ports.', [ev(text=RANGE)])
