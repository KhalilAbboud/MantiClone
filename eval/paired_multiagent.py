"""Step 10C-A: paired, read-only text smoke benchmark (no ticket writes).
Default is a local case listing. --live explicitly allows provider calls.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VERSION = '10c-paired-v1'
B = 'BROCADEG620'
S = 'SAN-MAN-001'
BACKENDS = ('groq', 'multiagent')
MODEL = 'openai/gpt-oss-120b'
ROUTER = '@cf/openai/gpt-oss-20b'
# Independent synthetic requests; no private incident data. Expectations are
# behavior/structural checks, not human factual accuracy scores.
CASES = (
    ('P01', 'Je vois orange et alarme AL-01 affichée sur le contrôleur A, que dois-je vérifier ?', None, 'answered', (S,), 'incident', True),
    ('P02', 'Que signifie AL-01 ?', None, 'answered', (S,), 'lookup', False),
    ('P03', 'Le chemin fibre de HBA1 de la maquette pédagogique est dégradé, on fait quoi ?', None, 'answered', (S,), 'incident', True),
    ('P04', 'How many SFP+ and QSFP ports does the G620 have?', None, 'answered', (B,), 'lookup', False),
    ('P05', 'Que contrôle précisément le LUN masking ?', S, 'answered', (S,), 'lookup', False),
    ('P06', 'Je vois un voyant orange. Que faire ?', None, 'needs_clarification', (), 'incident', False),
    ('P07', 'Que signifie AL-03 ?', None, 'escalate', (), None, False),
    ('P08', 'Que signifie AL-01 ?', B, 'needs_clarification', (), None, False),
    ('P09', 'À quoi sert le code Xid 79 du GPU NVIDIA ?', None, 'insufficient_evidence', (), 'lookup', False),
    ('P10', 'Can you prepare a maintenance ticket for the AL-01 alert?', None, 'answered', (S,), 'ticket_request', True),
)


def selected_cases(ids):
    if not ids:
        return CASES
    wanted = set(ids)
    if wanted - {c[0] for c in CASES}:
        raise ValueError('unknown case')
    return tuple(c for c in CASES if c[0] in wanted)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')


def sha(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def count(value):
    return value if type(value) is int and value >= 0 else None


def measured_row(case, backend, out, calls, ticket, elapsed, wait):
    cid, question, manual, expected, docs, intent, wants_ticket = case
    final = out['final']
    scope = tuple(out.get('document_ids') or ())
    cited = list(final.citations)
    evidence = list(out.get('evidence') or ())
    shown = list(out.get('shown_evidence') or ())
    keys = {(e.document_id, e.element_id, e.page) for e in shown}
    valid = sum((c.document_id, c.element_id, c.page) in keys for c in cited)
    routed_docs = set(scope)
    source_docs = {e.document_id for e in evidence + shown} | {c.document_id for c in cited}
    # Scope is meaningful on answerable requests; a non-answer must not expose citations.
    # Baseline may have searched on an out-of-scope request; record separately.
    scope_ok = routed_docs == set(docs) if docs else None
    citation_ok = valid == len(cited) and (bool(cited) if expected == 'answered' else not cited)
    evidence_scope_ok = source_docs <= set(docs) if docs else not source_docs
    router_intent = out.get('semantic_intent') if backend == 'multiagent' else None
    intent_ok = router_intent == intent if backend == 'multiagent' and intent is not None else None
    call_count = count(out.get('llm_calls'))
    guard_ok = not calls and call_count == 0 if cid in ('P07', 'P08') else True
    if backend == 'multiagent' and cid in ('P06', 'P09'):
        guard_ok = guard_ok and call_count == 1 and len(calls) == 1 and all(c.get('model') == ROUTER for c in calls)
    checks = {'status': final.status == expected, 'scope': scope_ok,
              'citation_structure': citation_ok, 'evidence_scope': evidence_scope_ok,
              'intent': intent_ok, 'ticket_offer': ticket == wants_ticket,
              'guard': guard_ok, 'call_budget': call_count is not None and call_count <= 6 and len(calls) == call_count}
    row = {'case_id': cid, 'backend': backend, 'status': final.status,
           'scope': list(scope), 'intent': router_intent,
           'checks': checks, 'auto_pass': all(v is not False for v in checks.values()),
           'wall_seconds': round(elapsed, 4), 'processing_seconds': round(max(0, elapsed-wait), 4),
           'quota_wait_seconds': round(wait, 4), 'llm_calls': call_count,
           'router_seconds': out.get('semantic_elapsed_s') if backend == 'multiagent' else None,
           'citation_count': len(cited), 'valid_citations': valid, 'ticket_offer': ticket,
           'calls': [{'model': c.get('model'), 'seconds': c.get('seconds'),
                      'usage': {k: n for k in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens')
                                if (n := count((c.get('usage') or {}).get(k))) is not None}}
                     for c in calls]}
    # Separate local review content. Never imported into MLflow.
    review = {'case_id': cid, 'backend': backend, 'question': question, 'answer': final.answer,
              'status': final.status, 'clarification': final.clarification_question,
              'citations': [c.model_dump() for c in cited],
              'cited_evidence': [{'document_id': e.document_id, 'element_id': e.element_id,
                                 'page': e.page, 'text': e.text} for e in shown
                                if (e.document_id, e.element_id, e.page) in
                                {(c.document_id, c.element_id, c.page) for c in cited}],
              'human_factual_accuracy': None, 'human_citation_support': None}
    return row, review


def summarize(rows, case_ids):
    if len({(r['case_id'], r['backend']) for r in rows}) != len(rows):
        raise ValueError('duplicate case/backend')
    if any(r['case_id'] not in case_ids or r['backend'] not in BACKENDS for r in rows):
        raise ValueError('unexpected case/backend')
    complete_pairs = [cid for cid in case_ids if all(any(r['case_id'] == cid and r['backend'] == b for r in rows) for b in BACKENDS)]
    out = {'version': VERSION, 'expected_pairs': len(case_ids), 'completed_pairs': len(complete_pairs),
           'complete': len(complete_pairs) == len(case_ids), 'metric_scope': 'behavior_and_structure_not_factual_accuracy', 'backends': {}}
    for backend in BACKENDS:
        # Only matched cases enter comparison, never an incomplete provider run.
        rs = [r for r in rows if r['backend'] == backend and r['case_id'] in complete_pairs]
        metrics = {'n': len(rs), 'passed': sum(r['auto_pass'] for r in rs)}
        if rs:
            metrics['pass_rate'] = metrics['passed']/len(rs)
            metrics['processing_median_s'] = statistics.median(r['processing_seconds'] for r in rs)
            metrics['wall_median_s'] = statistics.median(r['wall_seconds'] for r in rs)
            metrics['processing_p95_s'] = sorted(r['processing_seconds'] for r in rs)[math.ceil(.95*len(rs))-1]
            metrics['model_calls'] = sum(r['llm_calls'] for r in rs if r['llm_calls'] is not None)
            metrics['missing_call_count_n'] = sum(r['llm_calls'] is None for r in rs)
            metrics['over_60s'] = sum(r['processing_seconds'] > 60 for r in rs)
            metrics['quota_wait_s'] = sum(r['quota_wait_seconds'] for r in rs)
            for name in ('status', 'scope', 'citation_structure', 'evidence_scope', 'intent', 'ticket_offer', 'guard', 'call_budget'):
                values = [r['checks'][name] for r in rs if r['checks'][name] is not None]
                metrics[name+'_n'] = len(values)
                if values:
                    metrics[name+'_rate'] = sum(values)/len(values)
            usage = {}
            for r in rs:
                for call in r['calls']:
                    model = call['model']
                    u = usage.setdefault(model, {'calls': 0, 'missing_usage': 0, 'prompt_tokens': 0, 'completion_tokens': 0})
                    u['calls'] += 1
                    values = call['usage']
                    u['missing_usage'] += int(not {'prompt_tokens', 'completion_tokens'} <= values.keys())
                    for k in ('prompt_tokens', 'completion_tokens'):
                        u[k] += values.get(k, 0)
            metrics['usage_by_model'] = usage
        out['backends'][backend] = metrics
    return out


def append(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(canonical(row).decode('utf-8')+'\n')
        f.flush()
        os.fsync(f.fileno())


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(canonical(obj)+b'\n')
    tmp.replace(path)


def run_live(args, cases):
    from dotenv import load_dotenv
    from MantiClone.agent import runtime, app_support
    from MantiClone.agent.graph import run_agent
    from MantiClone.agent.login import UserStore
    from MantiClone.agent.groq_compat import GroqBudget
    from MantiClone.evaluation.benchmark import Meter
    from MantiClone.evaluation.quota import Quota, QuotaLimits
    from MantiClone.ingest.load import connect
    from providers.semantic_router import classify_indexed, VERSION as ROUTER_VERSION
    from providers.cloudflare_backend import CloudflareBudget
    from telegram_tickets import TicketFlow
    from run_benchmark import manifest, live_catalog, code_fingerprint
    from MantiClone.retrieval.profile import retrieval_manifest
    load_dotenv(ROOT/'.env')
    os.chdir(ROOT)
    user = UserStore().authenticate(args.user, getpass.getpass('MaintiDoc password: '))
    if 'maintenance' not in user['groups']:
        raise PermissionError('maintenance required')
    # No graph MCP, no images, same frozen synthesis and judge settings.
    os.environ.update(GROQ_MODEL=MODEL, GROQ_JUDGE_MODEL=MODEL, ANSWER_PROMPT='v4', JUDGE_PROMPT='v3', GROQ_REASONING='low', MAINTIDOC_GROQ_VISION='0')
    ids = [c[0] for c in cases]
    directory = args.out.resolve()
    with connect() as conn:
        conn.rollback()
        conn.read_only = True
        if not {B, S} <= set(app_support.list_manuals(conn, list(user['groups']))):
            raise PermissionError('both manuals required')
        _, _, idx = live_catalog(conn, manifest())
        conn.rollback()
        budget = GroqBudget.from_env()
        limits = QuotaLimits()
        cf_budget = CloudflareBudget.from_env()
        config = {'version': VERSION, 'case_ids': ids, 'case_sha256': sha(cases),
                  'index_sha256': idx['fingerprint'], 'code_sha256': code_fingerprint(),
                  'extra_code_sha256': sha([(p, hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for p in
                      ('providers/semantic_router.py', 'providers/cloudflare_backend.py', 'providers/cloudflare_quota.py', 'eval/paired_multiagent.py', 'telegram_tickets.py')]),
                  'model': MODEL, 'router': ROUTER, 'router_version': ROUTER_VERSION, 'timeout_s': args.timeout,
                  'budget': [budget.prompt_tokens, budget.completion_tokens, budget.request_tokens],
                  'reasoning': 'low', 'retrieval': retrieval_manifest(),
                  'router_budget': [min(cf_budget.prompt_tokens, 2400), min(cf_budget.completion_tokens, 1024), min(cf_budget.request_tokens, 4096)],
                  'quota': [limits.tpm, limits.tpd, limits.rpm, limits.rpd], 'mcp': False,
                  'groups_sha256': sha(sorted(user['groups']))}
        config = json.loads(canonical(config))
        if directory.exists():
            if not args.resume or json.loads((directory/'run.json').read_text(encoding='utf-8')) != config:
                raise ValueError('existing run; use matching --resume or a new --out')
        else:
            if args.resume:
                raise ValueError('run directory missing')
            directory.mkdir(parents=True)
            save_json(directory/'run.json', config)
        rows = read_rows(directory/'rows.jsonl')
        summarize(rows, ids)
        done = {(r['case_id'], r['backend']) for r in rows}
        # Use actual Telegram eligibility logic without any API, pending ticket or write.
        flow = TicketFlow(app_support, None, None, None, None)
        if len(done) == len(cases)*2:
            print(json.dumps(summarize(rows, ids), indent=2)); return 0
        with Quota(ROOT/'eval/results/.groq_quota.json', limits) as quota:
            # Reload checkpoints after obtaining the shared exclusive ledger lock.
            rows = read_rows(directory/'rows.jsonl')
            summarize(rows, ids)
            done = {(r['case_id'], r['backend']) for r in rows}
            if len(done) == len(cases)*2:
                print(json.dumps(summarize(rows, ids), indent=2)); return 0
            original_client, original_graph = runtime.make_client, runtime.build_graph
            meters = {}
            graphs = {}
            start = time.monotonic()
            embed = runtime.default_embedder()
            embed.warmup()  # keep historical benchmark timing semantics
            embed_seconds = time.monotonic()-start
            from dataclasses import replace
            def paced_graph(deps, cfg):
                return original_graph(replace(deps, clock=quota.processing_clock), cfg)
            for backend in BACKENDS:
                def tapped(backend='groq', *, label=backend):
                    client, model = original_client(backend)
                    meter = Meter(quota.wrap(client))
                    meters[label] = meter
                    return meter, model
                classifier = (lambda q, u, **kw: classify_indexed(conn, q, u, **kw)) if backend == 'multiagent' else None
                with patch.object(runtime, 'make_client', tapped), patch.object(runtime, 'build_graph', paced_graph), patch.object(runtime, 'default_embedder', lambda: embed):
                    graph, _, _ = runtime.build_agent(conn, timeout_s=args.timeout, judge=True, mcp=False, clip=False, images=0,
                        backend='groq', adaptive_retrieval=True, photo_clip=False, groq_vision=False, semantic_classifier=classifier)
                    graphs[backend] = graph
            print(f'Cold embedding initialization: {embed_seconds:.2f}s (excluded from paired timings).', flush=True)
            try:
                for i, case in enumerate(cases):
                    cid, q, manual, *_ = case
                    order = BACKENDS if i % 2 == 0 else BACKENDS[::-1]
                    for backend in order:
                        if (cid, backend) in done:
                            continue
                        meter = meters[backend]
                        meter.calls.clear(); quota.begin_case()
                        start = time.monotonic()
                        try:
                            out = run_agent(graphs[backend], q, user, manual_id=manual)
                            elapsed = time.monotonic()-start
                            if quota.stop_reason or any(c.get('error') for c in meter.calls) or out.get('semantic_reason') in ('classifier_unavailable', 'local_preflight_failed', 'local_postflight_failed'):
                                print(f'BLOCKED {cid}/{backend}: provider, ledger or local preflight failure; resume later.', flush=True)
                                return 2
                            calls = list(meter.calls)
                            if out.get('semantic_attempted'):
                                calls.insert(0, {'model': ROUTER, 'seconds': out.get('semantic_elapsed_s'), 'usage': {
                                    'prompt_tokens': out.get('semantic_input_count'), 'completion_tokens': out.get('semantic_output_count')}})
                            ticket = flow.candidate(user, {'request_id': f'bench-{cid}', 'question': q, 'out': out}, q) is not None
                            row, review = measured_row(case, backend, out, calls, ticket, elapsed, quota.wait_s)
                        except Exception as exc:
                            print(f'BLOCKED {cid}/{backend}: {type(exc).__name__}; no verdict recorded.', flush=True)
                            return 2
                        finally:
                            conn.rollback()
                        review_dir = directory/'review'
                        review_dir.mkdir(exist_ok=True)
                        save_json(review_dir/f'{cid}_{backend}.json', review)
                        append(directory/'rows.jsonl', row)
                        rows.append(row)
                        save_json(directory/'summary.json', summarize(rows, ids))
                        print(f"{cid} {backend:10} {'PASS' if row['auto_pass'] else 'FAIL'} {row['status']} {row['processing_seconds']:.2f}s | {len(rows)}/{2*len(cases)}", flush=True)
            finally:
                save_json(directory/'summary.json', summarize(rows, ids))
    print(json.dumps(summarize(rows, ids), indent=2))
    print(f'Results: {directory}')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--live', action='store_true')
    ap.add_argument('--user', default='tech-1')
    ap.add_argument('--case', action='append', choices=[c[0] for c in CASES])
    ap.add_argument('--out', type=Path, default=ROOT/'eval/results/10c_paired')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--timeout', type=float, default=120.0)
    args = ap.parse_args(argv)
    cases = selected_cases(args.case)
    if not args.live:
        for c in cases:
            print(c[0], c[1], '| expected:', c[3], ','.join(c[4]) or '-')
        print(f'{len(cases)} cases, {2*len(cases)} paired graph runs; no provider requests.')
        return 0
    if not finite(args.timeout) or not 1 <= args.timeout <= 900:
        ap.error('timeout must be between 1 and 900 seconds')
    try:
        return run_live(args, cases)
    except Exception as exc:
        print(f'Benchmark stopped: {type(exc).__name__}; check local config, database, dependencies and run directory.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
