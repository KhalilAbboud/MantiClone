"""Archive the completed Datacenter V2 QLoRA experiment in local MLflow.

Dry-run uses only the standard library. Real import reuses the existing Step 8B
local store and idempotent snapshot writer. No inference, raw text or weights
are sent to MLflow. The original results archive remains untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

VERSION = '9f-b-v1'
MODEL = 'HuggingFaceTB/SmolLM3-3B'
REVISION = 'c1f9e2cb15ec2191fafba9892e1db8bf986f3104'
SAN_SHA = 'caec09fa5cadf68924ac1c75194498aaa9329d8c5e5cf1071939b3b50002b3f9'
SOURCES = {'SAN-MAN-001': 'original_fact_split', 'BROCADE-G620': 'test',
           'LOGICMONITOR-ALERTS': 'train', 'DCIM-POLICIES': 'train',
           'SCHNEIDER-MAINTENANCE': 'train', 'SIEMENS-ALARMS': 'train',
           'NVIDIA-XID': 'train', 'NVIDIA-GPU-DEBUG': 'train'}
CONDITIONS = ('base_closed', 'base_rag', 'qlora_closed', 'qlora_rag')
SUBSETS = {'unseen_wording': 9, 'heldout_fact': 8, 'heldout_document': 10}
TRAIN_COUNTS = {'SAN-MAN-001': 120, 'LOGICMONITOR-ALERTS': 14,
                'DCIM-POLICIES': 16, 'SCHNEIDER-MAINTENANCE': 16,
                'SIEMENS-ALARMS': 16, 'NVIDIA-XID': 20, 'NVIDIA-GPU-DEBUG': 20}
TRAIN_EXPERIMENT = 'MaintiDoc - Datacenter V2 QLoRA Training'
EVAL_EXPERIMENT = 'MaintiDoc - Datacenter V2 QLoRA Evaluation'


@dataclass
class Snapshot:
    # Matches the existing import_mlflow.import_snapshot interface.
    experiment: str
    name: str
    params: dict
    metrics: dict
    artifacts: dict
    fingerprint: str
    history: list = field(default_factory=list)


class ArchiveError(ValueError):
    """Static, safe archive validation error."""


def require(ok, message):
    if not ok:
        raise ArchiveError(message)


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def same(a, b):
    return numeric(a) and numeric(b) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def sha(x):
    return isinstance(x, str) and re.fullmatch(r'[a-f0-9]{64}', x) is not None


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def reject_constant(_):
    raise ValueError('nonfinite JSON')


def parse(raw):
    return json.loads(raw, parse_constant=reject_constant)


def rows(raw):
    return [parse(line) for line in raw.splitlines() if line.strip()]


def unique_index(items, key):
    index = {r[key]: r for r in items}
    require(len(index) == len(items), 'duplicate row identifier')
    return index


class Archive:
    """Read only named members, no ZIP extraction and bounded decompression."""
    def __init__(self, z):
        self.z = z
        self.members = defaultdict(list)
        for member in z.infolist():
            self.members[member.filename].append(member)

    def member(self, name, limit):
        entries = self.members.get(name, [])
        require(len(entries) == 1 and not entries[0].is_dir()
                and 0 <= entries[0].file_size <= limit,
                'missing, duplicate or oversized artifact: ' + name)
        return entries[0]

    def read(self, name, limit=32 * 1024 * 1024):
        return self.z.read(self.member(name, limit))

    def hash(self, name, limit=512 * 1024 * 1024):
        # Stream large adapter; do not extract or load the model.
        h = hashlib.sha256()
        with self.z.open(self.member(name, limit)) as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()


def validate_manifest(a):
    m = parse(a.read('manifest.json'))
    require(m.get('status') == 'evaluation_complete'
            and m.get('experiment') == 'datacenter_qlora_v2'
            and m.get('model') == MODEL and m.get('model_revision') == REVISION
            and m.get('san_source_sha256') == SAN_SHA,
            'wrong or incomplete V2 experiment')
    for key, value in {'source_count': 8, 'train_examples': 222,
                       'validation_examples': 12, 'test_questions': 27,
                       'approved_extra_qa': 61, 'evaluated_responses': 108}.items():
        require(type(m.get(key)) is int and m[key] == value, 'wrong manifest count: ' + key)
    require(m.get('test_subsets') == SUBSETS and m.get('independent_document_test') is True,
            'unexpected test design')
    require(m.get('adapter_changed') is True and sha(m.get('initial_adapter_sha256'))
            and sha(m.get('trained_adapter_sha256'))
            and m['initial_adapter_sha256'] != m['trained_adapter_sha256'],
            'missing successful training evidence')
    require(m.get('human_review_status') == 'pending', 'unsupported human review status')
    require(type(m.get('optimizer_steps')) is int and m['optimizer_steps'] > 0,
            'invalid optimizer step count')
    for key in ('train_loss', 'validation_loss', 'peak_allocated_gib', 'trainable_fraction'):
        require(numeric(m.get(key)) and m[key] >= 0, 'invalid training metric: ' + key)
    require(type(m.get('trainable_parameters')) is int and type(m.get('total_parameters')) is int
            and 0 < m['trainable_parameters'] < m['total_parameters']
            and same(m['trainable_fraction'], m['trainable_parameters']/m['total_parameters']),
            'invalid trainable parameter count')
    for key, name in [('source_manifest_sha256','source_manifest.json'),
                      ('source_passages_sha256','source_passages.jsonl'),
                      ('fact_file_sha256','fact_groups.jsonl'),
                      ('adapter_file_sha256','adapter/adapter_model.safetensors')]:
        require(sha(m.get(key)) and a.hash(name) == m[key], 'artifact hash mismatch: ' + name)
    require(sha(m.get('reviewed_qa_sha256')), 'missing reviewed QA identity')
    # The original reviewed CSV is not included in this ZIP: its digest is provenance only.
    return m


def validate_corpus(a, m):
    source = unique_index(parse(a.read('source_manifest.json')), 'doc_id')
    require(set(source) == set(SOURCES), 'unexpected source documents')
    for doc, split in SOURCES.items():
        r = source[doc]
        require(r.get('split') == split and sha(r.get('sha256'))
                and type(r.get('passages')) is int and r['passages'] > 0,
                'invalid source metadata')
    require(source['SAN-MAN-001']['sha256'] == SAN_SHA, 'wrong SAN source')
    passages = rows(a.read('source_passages.jsonl'))
    require(Counter(r['doc_id'] for r in passages) == Counter({d: r['passages'] for d,r in source.items()}),
            'source passage counts mismatch')
    facts = rows(a.read('fact_groups.jsonl'))
    fact_by_id = unique_index(facts, 'id')
    require(len(facts) == 105 and all(r['doc_id'] in source for r in facts), 'unexpected fact groups')
    train, val, test = (rows(a.read(n)) for n in ('train.jsonl','validation.jsonl','test.jsonl'))
    for data, count in ((train, m['train_examples']), (val, m['validation_examples']), (test, m['test_questions'])):
        require(len(unique_index(data,'id')) == count, 'dataset row count mismatch')
        require(all(r['group'] in fact_by_id and r['doc_id'] == fact_by_id[r['group']]['doc_id'] for r in data),
                'unknown or inconsistent fact group')
    require(Counter(r['doc_id'] for r in train) == Counter(TRAIN_COUNTS)
            and Counter(r['doc_id'] for r in val) == {'SAN-MAN-001': 12}, 'unexpected train/validation source split')
    require(Counter(r['subset'] for r in test) == Counter(SUBSETS), 'unexpected evaluation split')
    require(all(r['doc_id'] == ('BROCADE-G620' if r['subset']=='heldout_document' else 'SAN-MAN-001') for r in test),
            'held-out document leakage')
    groups = {s: {r['group'] for r in data} for s,data in [('train',train),('validation',val),('test',test)]}
    require(Counter(r['split'] for r in facts) == m.get('group_counts'), 'fact group count mismatch')
    require(groups['train'] == {r['id'] for r in facts if r['split']=='train'}
            and groups['validation'] == {r['id'] for r in facts if r['split']=='validation'}
            and groups['test'] - groups['train'] == {r['id'] for r in facts if r['split']=='test'},
            'fact group split mismatch')
    require(not groups['train'] & groups['validation'] and not groups['test'] & groups['validation'], 'validation leakage')
    require(groups['train'] & groups['test'] == {r['group'] for r in test if r['subset']=='unseen_wording'},
            'unexpected train/test fact overlap')
    require(not {r['question'] for r in train} & {r['question'] for r in test}, 'exact question leakage')
    corpus = [{'doc_id': d, 'split': r['split'], 'sha256': r['sha256'], 'passages': r['passages'],
               'train_rows': sum(x['doc_id']==d for x in train),
               'validation_rows': sum(x['doc_id']==d for x in val), 'test_rows': sum(x['doc_id']==d for x in test)}
              for d,r in sorted(source.items())]
    return unique_index(test,'id'), corpus


def validate_training(a, m):
    logs = parse(a.read('trainer_log.json'))
    metrics = parse(a.read('training_metrics.json'))
    require(same(metrics.get('train_loss'), m['train_loss']) and same(metrics.get('eval_loss'), m['validation_loss']),
            'training summary mismatch')
    require(numeric(metrics.get('train_runtime')) and metrics['train_runtime'] > 0, 'invalid training duration')
    history, evals = [], []
    for r in logs:
        step = r.get('step')
        require(type(step) is int and 0 <= step <= m['optimizer_steps'], 'invalid training step')
        for key in ('loss','grad_norm','learning_rate','eval_loss'):
            if key not in r:
                continue
            value = r[key]
            require(numeric(value) and value >= 0, 'invalid training history')
            if key == 'eval_loss':
                evals.append((step, r.get('epoch'), value))
            else:
                history.append((key,value,step))
    # HF Trainer's final evaluation happens after load_best_model_at_end. Separate
    # it from the epoch evaluation at the same optimizer step.
    require(type(m.get('epochs')) is int and len(evals) == m['epochs'] + 1,
            'unexpected epoch evaluation count')
    epoch_evals, restored = evals[:-1], evals[-1]
    require([e for _,e,_ in epoch_evals] == list(range(1,m['epochs']+1))
            and all(x[0] < y[0] for x,y in zip(epoch_evals,epoch_evals[1:]))
            and restored[0] == epoch_evals[-1][0] == m['optimizer_steps'], 'unexpected epoch steps')
    best = min(epoch_evals,key=lambda r:r[2])
    require(same(restored[2], best[2]) and same(restored[2], m['validation_loss']), 'restored checkpoint loss mismatch')
    require(any(k=='loss' for k,_,_ in history), 'missing training curve')
    history.extend(('eval_loss',loss,step) for step,_,loss in epoch_evals)
    history.append(('restored_eval_loss', restored[2],restored[0]))
    values = {k:m[k] for k in ('train_loss','validation_loss','peak_allocated_gib','optimizer_steps','trainable_fraction')}
    values.update(train_runtime_s=metrics['train_runtime'], best_epoch=int(best[1]), best_step=best[0],
                  last_epoch_eval_loss=epoch_evals[-1][2], best_epoch_eval_loss=best[2])
    return history, values, [{'step':s,'epoch':e,'eval_loss':v} for s,e,v in epoch_evals]


def lexical_metrics(prediction, reference):
    # Same normalization and token-overlap formula as the completed notebook.
    def words(value):
        value = unicodedata.normalize('NFKD', value.lower())
        return re.findall(r'[a-z0-9]+', ''.join(c for c in value if not unicodedata.combining(c)))
    p,r=words(prediction),words(reference)
    overlap=sum((Counter(p)&Counter(r)).values())
    return int(bool(r) and p==r), 2*overlap/(len(p)+len(r)) if p and r else 0.0


def validate_evaluation(a, test):
    retrieval = unique_index(rows(a.read('retrieval.jsonl')), 'id')
    require(set(retrieval) == set(test), 'incomplete retrieval results')
    for ident,r in retrieval.items():
        ids = r['retrieved_ids']
        require(isinstance(ids,list) and len(ids)<=3 and all(isinstance(x,str) for x in ids)
                and len(set(ids)) == len(ids) and r['target'] == test[ident]['chunk_id']
                and type(r.get('hit_at_3')) is bool and r['hit_at_3'] == (r['target'] in ids), 'invalid retrieval result')
    data = rows(a.read('all_answers.jsonl'))
    require(len(data)==108, 'incomplete evaluation')
    by_condition = defaultdict(list)
    for r in data:
        ident, c = r['id'],r['condition']
        require(ident in test and c in CONDITIONS, 'unknown evaluation row')
        t = test[ident]
        require(re.fullmatch(r'(?:wording_[A-Z][0-9]{2}|fact_[A-Z][0-9]{2}_[0-9]+|fact_qa-[a-f0-9]{24}_[0-9]+)',ident)
                and (r['subset'],r['group'],r['reference_document']) == (t['subset'],t['group'],t['doc_id']), 'evaluation identity mismatch')
        require(r['question']==t['question'] and r['reference']==t['answer'], 'evaluation question/reference mismatch')
        require(all(numeric(r.get(k)) and 0<=r[k]<=1 for k in ('exact_match','token_f1'))
                and numeric(r.get('latency_s')) and r['latency_s']>=0
                and type(r.get('generated_tokens')) is int and r['generated_tokens']>=0, 'invalid evaluation metric')
        em,f1=lexical_metrics(r['prediction'],r['reference'])
        require(same(r['exact_match'],em) and same(r['token_f1'],f1), 'lexical metric/prediction mismatch')
        if c.endswith('_closed'):
            require(r.get('retrieval_hit_at_3') is None and r.get('retrieved_ids')==[], 'closed-book retrieval not applicable')
        else:
            require(r['retrieved_ids']==retrieval[ident]['retrieved_ids']
                    and type(r.get('retrieval_hit_at_3')) is bool
                    and r['retrieval_hit_at_3']==retrieval[ident]['hit_at_3'], 'retrieval/evaluation mismatch')
        by_condition[c].append(r)
    require(all(set(unique_index(by_condition[c],'id'))==set(test) for c in CONDITIONS), 'unpaired evaluation conditions')
    summary_rows = parse(a.read('evaluation_summary.json'))
    summary = {(r['condition'],r['subset']):r for r in summary_rows}
    require(len(summary_rows)==len(summary)==16 and set(summary)=={(c,s) for c in CONDITIONS for s in ('all',*SUBSETS)}, 'invalid evaluation summary')
    result = {}
    for condition in CONDITIONS:
        metrics, clean = {}, []
        for subset in ('all',*SUBSETS):
            group = [r for r in by_condition[condition] if subset=='all' or r['subset']==subset]
            computed = {'n':len(group), 'token_f1':statistics.mean(r['token_f1'] for r in group),
                        'exact_match':statistics.mean(r['exact_match'] for r in group),
                        'median_latency_s':statistics.median(r['latency_s'] for r in group)}
            hits = [int(r['retrieval_hit_at_3']) for r in group if r['retrieval_hit_at_3'] is not None]
            if hits:
                computed['retrieval_hit_at_3'] = statistics.mean(hits)
            row = summary[condition,subset]
            require(all(same(row.get(k),v) for k,v in computed.items())
                    and (hits or row.get('retrieval_hit_at_3') is None)
                    and row.get('human_accuracy') is None, 'evaluation summary mismatch')
            computed['median_generated_tokens'] = statistics.median(r['generated_tokens'] for r in group)
            metrics.update({subset+'.'+k:v for k,v in computed.items()})
            clean.append({'condition':condition,'subset':subset,**computed,'human_accuracy':None})
        if condition.startswith('qlora_'):
            base = unique_index(by_condition[condition.replace('qlora_','base_',1)], 'id')
            for subset in ('all',*SUBSETS):
                group = [r for r in by_condition[condition] if subset=='all' or r['subset']==subset]
                metrics[subset+'.f1_gain_vs_base'] = statistics.mean(r['token_f1']-base[r['id']]['token_f1'] for r in group)
                metrics[subset+'.f1_improved_n'] = sum(r['token_f1']>base[r['id']]['token_f1'] for r in group)
        scores = [{k:r[k] for k in ('id','subset','reference_document','exact_match','token_f1','latency_s','generated_tokens','retrieval_hit_at_3')} for r in by_condition[condition]]
        result[condition] = metrics, clean, scores
    return result


def build_snapshots(path):
    """Validate the original results ZIP and return exactly five safe snapshots."""
    with zipfile.ZipFile(path) as z:
        a = Archive(z)
        m = validate_manifest(a)
        test, corpus = validate_corpus(a,m)
        history, train_values, epoch_rows = validate_training(a,m)
        results = validate_evaluation(a,test)
        # Canonical fingerprint includes verified metadata and archived numeric records.
        fp = digest(canonical([VERSION,m,corpus,history,train_values,results]))
        params = {k:m[k] for k in ('model','model_revision','san_source_sha256','source_manifest_sha256',
                                   'source_passages_sha256','reviewed_qa_sha256','fact_file_sha256','adapter_file_sha256',
                                   'source_count','train_examples','validation_examples','test_questions','evaluated_responses',
                                   'approved_extra_qa','trainable_parameters','total_parameters','independent_document_test')}
        for k in ('seed','max_seq_len','max_new_tokens','epochs','learning_rate','lora_r','lora_alpha','gradient_accumulation','retrieval_k'):
            require(numeric(m.get(k)), 'missing training configuration: '+k)
            params[k]=m[k]
        params.update(experiment='datacenter_qlora_v2', precision='NF4 QLoRA notebook (not GGUF)',
                      human_review_status='pending', metric_scope='lexical_proxies_not_factual_accuracy',
                      test_corpus='SAN-MAN-001 and held-out BROCADE-G620',
                      reviewed_qa_hash_verified=False)
        train = Snapshot(TRAIN_EXPERIMENT,'SmolLM3-3B Datacenter V2',params,train_values,
                         {'corpus.json':corpus,'training_history.json':[{'metric':k,'value':v,'step':s} for k,v,s in history],
                          'epoch_evaluations.json':epoch_rows},digest(canonical([fp,'training'])),history)
        snapshots = [train]
        for condition in CONDITIONS:
            metrics,clean,scores = results[condition]
            snapshots.append(Snapshot(EVAL_EXPERIMENT,condition,{**params,'condition':condition,
                            'adapted':condition.startswith('qlora_'),'rag':condition.endswith('_rag')},metrics,
                            {'evaluation_summary.json':clean,'case_scores.json':scores,'corpus.json':corpus},
                            digest(canonical([fp,condition]))))
        return snapshots


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',required=True,type=Path,help='Original datacenter_qlora_v2_results_*.zip')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args(argv)
    try:
        snapshots=build_snapshots(args.results)
    except ArchiveError as exc:
        print('REJECTED V2 archive:',str(exc),file=sys.stderr)
        return 1
    except (ValueError,KeyError,TypeError,AttributeError,OSError,zipfile.BadZipFile,RuntimeError) as exc:
        # Do not print arbitrary archive fields or source excerpts.
        print('REJECTED V2 archive:',type(exc).__name__,file=sys.stderr)
        return 1
    for snapshot in snapshots:
        print(f'validated: {snapshot.experiment} | {snapshot.name}')
    if args.dry_run:
        print('5 validated snapshots; no files written; no model requests.')
        return 0
    # Existing persistence and deduplication contract, same DB as the Streamlit launcher.
    # Import only after full archive validation.
    try:
        from import_mlflow import STORE, import_snapshot
        from mlflow.tracking import MlflowClient
        STORE.mkdir(parents=True,exist_ok=True)
        client=MlflowClient(tracking_uri='sqlite:///'+(STORE/'tracking.db').as_posix())
        for snapshot in snapshots:
            status=import_snapshot(client,snapshot,STORE/'artifacts')
            print(f'{status}: {snapshot.experiment} | {snapshot.name}')
    except Exception as exc:
        print('MLflow import failed:',type(exc).__name__,file=sys.stderr)
        return 1
    print('5 snapshots processed; no model requests.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
