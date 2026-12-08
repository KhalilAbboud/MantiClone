"""Import immutable benchmark snapshots and SAN QLoRA logs into local MLflow.
Stdlib dry-run; no agent, DB, provider, model download, or raw text upload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'eval' / 'mlflow_tracking'
VERSION = '8b-v1'
PDF_SHA = 'caec09fa5cadf68924ac1c75194498aaa9329d8c5e5cf1071939b3b50002b3f9'
CONDITIONS = ('base_closed', 'base_rag', 'qlora_closed', 'qlora_rag')
SUBSETS = ('all', 'unseen_wording', 'heldout_fact')
CATEGORIES = {'text', 'visual', 'mcp', 'uncertainty', 'acl_approval', 'injection', 'judge', 'dev'}
STATUSES = {'answered', 'partial', 'failed', 'refused', 'escalate', 'needs_clarification', 'insufficient_evidence', 'error', 'retrieval_only', 'not_applicable', 'skipped'}
RANK = ('recall_at_5', 'ndcg_at_5', 'mrr_at_10', 'hit_at_5', 'hit_at_10')
SUMMARY = ('expected', 'recorded', 'completed', 'skipped', 'auto_pass', 'retrieval_n', 'citation_structural_validity', 'citation_count', 'visual_match_correct', 'visual_match_n', 'latency_median_s', 'latency_p95_s', 'simple_latency_p95_s', 'simple_latency_n', 'wall_latency_p95_s', 'simple_wall_latency_p95_s', 'benchmark_quota_wait_s', 'api_attempts', 'retrieval_latency_median_s', 'retrieval_latency_p95_s', 'mean_selected_gold_fraction', 'mean_gold_cited_fraction', 'semantic_accuracy', 'semantic_citation_support')
TOKEN_KEYS = ('calls', 'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'calls_without_usage')


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def digest(x):
    return hashlib.sha256(x).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def numeric(obj, keys):
    return {k: obj[k] for k in keys if number(obj.get(k))}


def safe_id(x, pattern=r'[A-Za-z0-9][A-Za-z0-9_.:/-]{0,100}'):
    # Only identifiers in explicit schema fields; omit URL-like values and credential prefixes.
    return (isinstance(x, str) and re.fullmatch(pattern, x) is not None and '://' not in x
            and not re.search(r'(?i)(?:^|[/_-])(?:sk-|gsk_|ghp_|xox[baprs]-|nvapi-|bearer|api[_-]?key|secret|password|token)[a-z0-9_-]*', x))


def safe_text(x):
    return x if safe_id(x) else None


def sha(x):
    return isinstance(x, str) and re.fullmatch(r'[a-f0-9]{64}', x) is not None


def json_load(raw):
    return json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def jsonl(raw):
    return [json_load(line) for line in raw.splitlines() if line.strip()]


def same(a, b):
    return number(a) and number(b) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


@dataclass
class Snapshot:
    experiment: str
    name: str
    params: dict
    metrics: dict
    artifacts: dict
    fingerprint: str
    history: list = field(default_factory=list)


def config_params(config):
    p = {}
    for key in ('version', 'suite', 'backend', 'profile', 'synthesis_model', 'judge_model', 'vision_model', 'answer_prompt', 'judge_prompt', 'reasoning_effort', 'python_version', 'schema_mode'):
        if safe_id(config.get(key)):
            p[key] = config[key]
    for key in ('judge', 'adaptive_retrieval', 'retrieval_only', 'text_clip', 'graph_mcp', 'timeout_s', 'pause_s'):
        if number(config.get(key)) or type(config.get(key)) is bool:
            p[key] = config[key]
    for key in ('dataset_sha256', 'code_sha256'):
        if sha(config.get(key)):
            p[key] = config[key]
    idx = config.get('index') or {}
    if sha(idx.get('fingerprint')):
        p['index_fingerprint'] = idx['fingerprint']
    for key, value in (config.get('source_pdfs') or {}).items():
        if key in ('BROCADEG620', 'SAN-MAN-001') and isinstance(value, dict):
            if sha(value.get('sha256')):
                p[f'source.{key}.sha256'] = value['sha256']
            if safe_id(value.get('revision')):
                p[f'source.{key}.revision'] = value['revision']
    for fieldname, keys in [('retrieval_configuration', ('profile', 'rank_depth', 'direct_hits', 'english_stopwords', 'reranker', 'reranker_pool', 'adaptive_rule', 'complex_answer_policy')), ('budget', ('prompt', 'completion', 'request')), ('quota', ('policy', 'tpm', 'tpd', 'rpm', 'rpd', 'requests_per_minute', 'requests_per_24h')), ('reasoning_effort', ('synthesis', 'judge', 'vision'))]:
        nested = config.get(fieldname)
        if isinstance(nested, dict):
            for key in keys:
                v = nested.get(key)
                if number(v) or type(v) is bool or safe_id(v):
                    p[f'{fieldname}.{key}'] = v
    p['case_selection_sha256'] = digest(canonical(config['case_ids']))
    return p


def summarize_cases(rows):
    out = []
    for row in rows:
        r = {'id': row['id'], 'category': row['category'], 'kind': row['kind'], 'skipped': bool(row.get('skipped'))}
        if row.get('difficulty') in ('simple', 'composite', 'complex'):
            r['difficulty'] = row['difficulty']
        if row.get('status') in STATUSES:
            r['status'] = row['status']
        if type(row.get('auto_pass')) is bool:
            r['auto_pass'] = row['auto_pass']
        r.update(numeric(row, ('seconds', 'wall_seconds', 'quota_wait_s', 'selected_gold_fraction', 'gold_cited_fraction', 'valid_citations', 'llm_calls', 'mcp_calls')))
        if row.get('retrieval') is not None:
            r['retrieval'] = numeric(row['retrieval'], RANK)
        if row.get('retrieval_profile_used') in ('baseline', 'wide', 'rerank', 'adaptive'):
            r['retrieval_profile_used'] = row['retrieval_profile_used']
        if type(row.get('visual_correct')) is bool:
            r['visual_correct'] = row['visual_correct']
        out.append(r)
    return out


def benchmark_snapshot(directory):
    directory = Path(directory)
    config = json_load((directory / 'run.json').read_bytes())
    summary = json_load((directory / 'summary.json').read_bytes())
    rows = jsonl((directory / 'rows.jsonl').read_bytes()) if (directory / 'rows.jsonl').is_file() else []
    # Check the checkpoint/summary pair. A concurrent or interrupted writer must be retried, not imported as fact.
    ids = config['case_ids']
    require(isinstance(ids, list) and all(safe_id(x, r'[A-Z][A-Z0-9-]{1,20}') for x in ids) and len(ids) == len(set(ids)), 'invalid case selection')
    require(config['version'] == summary['version'] == '8a-v1', 'unsupported benchmark version')
    seen = [r['id'] for r in rows]
    require(len(seen) == len(set(seen)) and set(seen) <= set(ids), 'invalid checkpoint IDs')
    require(all(r['category'] in CATEGORIES and r['kind'] in {'graph', 'retrieval', 'guard', 'approval', 'mcp', 'judge'} for r in rows), 'unexpected case type')
    done = [r for r in rows if not r.get('skipped')]
    require(all(type(r.get('auto_pass')) is bool for r in done), 'invalid pass flag')
    counts = {'expected': len(ids), 'recorded': len(rows), 'completed': len(done), 'skipped': len(rows)-len(done), 'auto_pass': sum(r['auto_pass'] for r in done)}
    require(all(same(summary.get(k), v) for k,v in counts.items()) and summary.get('complete_run') is (set(seen) == set(ids)), 'summary/checkpoint mismatch')
    p = config_params(config)
    p['complete_run'] = summary['complete_run']
    p['metric_scope'] = 'automatic_proxies_not_factual_accuracy'
    metrics = numeric(summary, SUMMARY)
    if done:
        metrics['auto_pass_rate'] = counts['auto_pass']/len(done)
    if ids:
        metrics['recorded_fraction'] = len(rows)/len(ids)
    if (s := summary.get('retrieval_means')) is not None:
        metrics.update({'retrieval.'+k:v for k,v in numeric(s, RANK).items()})
    # Preserve denominators, distinguish complexity and categories, and never average unrelated runs.
    for group_key, prefix in [('category', 'category'), ('difficulty', 'difficulty')]:
        for key in sorted({r.get(group_key) for r in done if isinstance(r.get(group_key), str)}):
            if key not in (CATEGORIES if group_key == 'category' else {'simple','composite','complex'}):
                continue
            group = [r for r in done if r.get(group_key)==key]
            n, passed = len(group), sum(r['auto_pass'] for r in group)
            metrics.update({f'{prefix}.{key}.n':n, f'{prefix}.{key}.passed':passed, f'{prefix}.{key}.pass_rate':passed/n})
    # Bxx and Sxx are the formal text dataset IDs (Brocade and SAN).
    for prefix, document in [('B', 'BROCADEG620'), ('S', 'SAN-MAN-001')]:
        group = [r for r in done if r['category']=='text' and re.fullmatch(prefix+r'[0-9]{2}',r['id'])]
        for difficulty in ('all','simple','composite','complex'):
            selected = [r for r in group if difficulty=='all' or r.get('difficulty')==difficulty]
            if selected:
                stem=f'corpus.{document}.{difficulty}.'
                passed=sum(r['auto_pass'] for r in selected)
                metrics.update({stem+'n':len(selected),stem+'passed':passed,stem+'pass_rate':passed/len(selected)})
    totals = Counter()
    model_usage = {}
    for model, usage in (summary.get('model_usage') or {}).items():
        if not isinstance(usage, dict):
            continue
        values = numeric(usage, TOKEN_KEYS)
        require(all(v >= 0 for v in values.values()), 'negative token count')
        totals.update(values)
        if safe_id(model):
            model_usage[model] = values
    metrics.update({'usage.'+k:v for k,v in totals.items()})
    if 'prompt_tokens' in totals and 'completion_tokens' in totals:
        metrics['usage.total_tokens'] = totals['prompt_tokens']+totals['completion_tokens']
    if p.get('synthesis_model') != p.get('judge_model'):
        for role in ('synthesis', 'judge'):
            if (model := p.get(role+'_model')) in model_usage:
                metrics.update({f'usage.{role}_model.{k}':v for k,v in model_usage[model].items()})
    statuses = {k:v for k,v in numeric(summary.get('statuses') or {}, STATUSES).items()}
    metrics.update({'status.'+k:v for k,v in statuses.items()})
    clean = {'parameters':p, 'metrics':metrics, 'model_usage':model_usage, 'missing_metrics':[k for k in SUMMARY if summary.get(k) is None], 'case_ids':ids, 'note':'Automatic proxies; reasoning tokens are already included in completion tokens. No raw answers or evidence imported.'}
    fingerprint = digest(canonical([VERSION, config, summary, rows]))
    # Source names only, no machine/user absolute path or unfiltered metadata.
    name = directory.name if safe_id(directory.name, r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}') else 'benchmark-'+fingerprint[:12]
    experiment = ('MaintiDoc - Retrieval' if config.get('retrieval_only') is True else 'MaintiDoc - Benchmark')
    return Snapshot(experiment, name, p, metrics, {'summary.json':clean, 'cases.json':summarize_cases(rows)}, fingerprint)


def qlora_snapshots(path):
    # Exact file names at zip root or extracted directory; never extract arbitrary archive members.
    path = Path(path)
    z = zipfile.ZipFile(path) if path.is_file() else None
    try:
        def read(name, limit=32*1024*1024):
            if z:
                matches = [i for i in z.infolist() if i.filename == name]
                require(len(matches)==1 and matches[0].file_size <= limit, 'missing/oversized/duplicate QLoRA artifact')
                return z.read(matches[0])
            f = path / name
            require(f.is_file() and f.stat().st_size <= limit, 'missing/oversized QLoRA artifact')
            return f.read_bytes()
        m = json_load(read('manifest.json'))
        s = json_load(read('evaluation_summary.json'))
        answers = jsonl(read('all_answers.jsonl'))
        logs = json_load(read('trainer_log.json'))
        require(m.get('status') == 'evaluation_complete' and m.get('document_id')=='SAN-MAN-001' and m.get('document_revision')=='1.1' and m.get('source_sha256')==PDF_SHA, 'wrong or incomplete SAN experiment')
        require(m.get('model')=='HuggingFaceTB/SmolLM3-3B' and m.get('model_revision')=='c1f9e2cb15ec2191fafba9892e1db8bf986f3104', 'unexpected base model')
        require(m.get('adapter_changed') is True and number(m.get('optimizer_steps')) and m['optimizer_steps']>0 and sha(m.get('initial_adapter_sha256')) and sha(m.get('trained_adapter_sha256')) and m['initial_adapter_sha256']!=m['trained_adapter_sha256'], 'missing successful training evidence')
        require(sha(m.get('adapter_file_sha256')) and digest(read('adapter/adapter_model.safetensors', 512*1024*1024))==m['adapter_file_sha256'], 'adapter hash mismatch')
        require(sha(m.get('fact_file_sha256')) and digest(read('fact_groups.jsonl'))==m['fact_file_sha256'], 'dataset hash mismatch')
        require(m.get('evaluated_responses')==68 and len(answers)==68 and len(s)==12, 'incomplete evaluation')
        by_condition = defaultdict(list)
        for a in answers:
            require(a.get('condition') in CONDITIONS and a.get('subset') in SUBSETS[1:] and safe_id(a.get('id'),r'(?:wording|fact)_[A-Z][0-9]{2}'), 'invalid QLoRA answer identity')
            require(all(number(a.get(k)) and 0<=a[k]<=1 for k in ('exact_match','token_f1')) and number(a.get('latency_s')) and a['latency_s']>=0, 'invalid QLoRA score')
            require(a.get('retrieval_hit_at_3') is None if a['condition'].endswith('_closed') else type(a.get('retrieval_hit_at_3')) is bool, 'invalid retrieval hit')
            by_condition[a['condition']].append(a)
        signatures = [set((a['id'],a['subset']) for a in by_condition[c]) for c in CONDITIONS]
        require(all(len(by_condition[c])==17 and len(sig)==17 and sig==signatures[0] for c,sig in zip(CONDITIONS,signatures)), 'unpaired conditions')
        require(Counter(subset for _,subset in signatures[0])=={'unseen_wording':9,'heldout_fact':8}, 'unexpected subset counts')
        summary = {(r['condition'],r['subset']):r for r in s}
        require(set(summary)=={(c,t) for c in CONDITIONS for t in SUBSETS}, 'invalid evaluation summary')
        params = {k:m[k] for k in ('document_id','document_revision','model','model_revision','source_sha256','adapter_file_sha256','fact_file_sha256')}
        params.update(numeric(m, ('seed','max_seq_len','max_new_tokens','epochs','learning_rate','lora_r','lora_alpha','gradient_accumulation','retrieval_k','train_examples','validation_examples','test_questions','optimizer_steps')))
        params['human_review_status']='pending'
        params['precision']='NF4 QLoRA notebook (not GGUF)'
        fingerprint=digest(canonical([VERSION,m,s,answers,logs]))
        hist=[]
        for row in logs:
            if not number(row.get('step')) or row['step']<0 or int(row['step'])!=row['step']:
                continue
            for key,value in numeric(row, ('loss','eval_loss','learning_rate','grad_norm')).items():
                hist.append((key,value,int(row['step'])))
        require(any(k=='loss' for k,_,_ in hist) and any(k=='eval_loss' for k,_,_ in hist), 'training curves missing')
        result=[Snapshot('MaintiDoc - SAN QLoRA Training','SmolLM3-3B QLoRA',params,numeric(m, ('train_loss','validation_loss','peak_allocated_gib','optimizer_steps')),
                         {'training_history.json':[{'metric':k,'value':v,'step':step} for k,v,step in hist]},digest(canonical([fingerprint,'training'])),hist)]
        for condition in CONDITIONS:
            metrics={}
            clean=[]
            for subset in SUBSETS:
                group=[a for a in by_condition[condition] if subset=='all' or a['subset']==subset]
                expected={'n':len(group),'exact_match':statistics.mean(a['exact_match'] for a in group),'token_f1':statistics.mean(a['token_f1'] for a in group),'median_latency_s':statistics.median(a['latency_s'] for a in group)}
                hits=[int(a['retrieval_hit_at_3']) for a in group if a['retrieval_hit_at_3'] is not None]
                if hits:
                    expected['retrieval_hit_at_3']=statistics.mean(hits)
                row=summary[condition,subset]
                require(all(same(row.get(k),v) for k,v in expected.items()), 'QLoRA summary/answers mismatch')
                require(hits or row.get('retrieval_hit_at_3') is None,'closed-book retrieval score is not applicable')
                metrics.update({subset+'.'+k:v for k,v in expected.items()})
                clean.append({'condition':condition,'subset':subset,**expected,'human_accuracy':None})
            scores=[{k:a[k] for k in ('id','subset','exact_match','token_f1','latency_s','retrieval_hit_at_3')} for a in by_condition[condition]]
            result.append(Snapshot('MaintiDoc - SAN QLoRA Evaluation',condition,{**params,'condition':condition,'adapted':condition.startswith('qlora_'),'rag':condition.endswith('_rag'),'metric_scope':'lexical_proxies_not_factual_accuracy'},metrics,{'evaluation_summary.json':clean,'case_scores.json':scores},digest(canonical([fingerprint,condition]))))
        return result
    finally:
        if z:
            z.close()


def import_snapshot(client, snapshot, artifact_root):
    """Single-process importer. Identical completed snapshots are idempotent."""
    exp = client.get_experiment_by_name(snapshot.experiment)
    eid = exp.experiment_id if exp else client.create_experiment(snapshot.experiment, artifact_location=(artifact_root / snapshot.experiment.replace(' ','_')).as_uri())
    runs = client.search_runs([eid], filter_string=f"tags.maintidoc_snapshot = '{snapshot.fingerprint}'")
    if any(r.info.status=='FINISHED' for r in runs):
        return 'already imported'
    run = client.create_run(eid, tags={'mlflow.runName':snapshot.name,'maintidoc_snapshot':snapshot.fingerprint,'maintidoc_importer':VERSION,'source':'archived_offline_results'})
    rid = run.info.run_id
    try:
        for k,v in snapshot.params.items():
            client.log_param(rid,k,str(v))
        for k,v in snapshot.metrics.items():
            client.log_metric(rid,k,float(v))
        for k,v,step in snapshot.history:
            client.log_metric(rid,k,float(v),step=step)
        with tempfile.TemporaryDirectory(prefix='maintidoc-mlflow-') as tmp:
            for name, content in snapshot.artifacts.items():
                p=Path(tmp)/name
                p.write_bytes(canonical(content)+b'\n')
                client.log_artifact(rid,str(p))
        # Confirm real storage wrote the expected metadata and all artifacts before marking complete.
        persisted=client.get_run(rid).data
        require(all(persisted.params.get(k)==str(v) for k,v in snapshot.params.items()), 'parameter persistence mismatch')
        require(all(same(persisted.metrics.get(k),v) for k,v in snapshot.metrics.items()), 'metric persistence mismatch')
        require(set(snapshot.artifacts)<= {a.path for a in client.list_artifacts(rid)}, 'artifact persistence mismatch')
        client.set_terminated(rid,status='FINISHED')
    except BaseException:
        client.set_terminated(rid,status='FAILED')
        raise
    return 'imported'


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--benchmark-root',type=Path,default=ROOT/'eval'/'results')
    ap.add_argument('--qlora',action='append',type=Path,default=[],help='Original Kaggle results ZIP or extracted results directory')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args(argv)
    snapshots=[]
    errors=0
    for p in sorted(args.benchmark_root.glob('*/run.json')):
        if not (p.parent/'summary.json').is_file():
            print('SKIP:',p.parent.name,'no saved summary')
            continue
        try:
            snapshots.append(benchmark_snapshot(p.parent))
        except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
            print('REJECTED benchmark:', p.parent.name if safe_id(p.parent.name) else '<redacted>',type(exc).__name__,file=sys.stderr)
            errors+=1
    for p in args.qlora:
        try:
            snapshots.extend(qlora_snapshots(p))
        except (ValueError, OSError, TypeError, KeyError, AttributeError, zipfile.BadZipFile, RuntimeError) as exc:
            print('REJECTED QLoRA:',type(exc).__name__,file=sys.stderr)
            errors+=1
    if not snapshots:
        print('No valid archived results found.',file=sys.stderr)
        return 1
    client=None
    if not args.dry_run:
        from mlflow.tracking import MlflowClient
        STORE.mkdir(parents=True,exist_ok=True)
        client=MlflowClient(tracking_uri='sqlite:///'+(STORE/'tracking.db').as_posix())
    for snap in snapshots:
        status='validated' if args.dry_run else import_snapshot(client,snap,STORE/'artifacts')
        print(f'{status}: {snap.experiment} | {snap.name}')
    print(f'{len(snapshots)} snapshots; {errors} rejected; no model requests.')
    return int(errors>0)


if __name__=='__main__':
    raise SystemExit(main())
