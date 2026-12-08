"""Offline importer tests; no MLflow install, database or provider needed."""
import copy
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

path = Path(__file__).resolve().parents[1] / 'eval' / 'import_mlflow.py'
spec = importlib.util.spec_from_file_location('maintidoc_mlflow_import', path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def benchmark(tmp_path, *, complete=True, retrieval=False):
    folder=tmp_path/'8a8b_groq_complex_extended'
    folder.mkdir()
    config={'version':'8a-v1','case_ids':['B21','B22'],'backend':'groq','suite':'text','profile':'text','retrieval_only':retrieval,'synthesis_model':'openai/gpt-oss-120b','judge_model':'qwen/qwen3.8-27b','dataset_sha256':'a'*64,'code_sha256':'b'*64,'retrieval_configuration':{'profile':'adaptive','complex_answer_policy':'coverage-compact-review-v1','api_key':'SECRET_config'},'database_url':'SECRET_db'}
    rows=[{'id':'B21','category':'text','kind':'retrieval' if retrieval else 'graph','difficulty':'complex','auto_pass':True,'status':'answered','seconds':2.,'question':'SECRET_question','answer':'SECRET_answer','cited_evidence':['SECRET_evidence'],'retrieval':{'recall_at_5':1.}}, {'id':'B22','category':'text','kind':'graph','difficulty':'complex','auto_pass':False,'status':'failed','seconds':4.,'trace':['SECRET_trace']}]
    if not complete: rows.pop()
    summary={'version':'8a-v1','expected':2,'recorded':len(rows),'completed':len(rows),'skipped':0,'auto_pass':1,'complete_run':complete,'semantic_accuracy':None,'semantic_citation_support':None,'citation_structural_validity':1.,'latency_median_s':3.,'retrieval_means':{'recall_at_5':1.},'model_usage':{'openai/gpt-oss-120b':{'calls':1,'prompt_tokens':100,'completion_tokens':50,'reasoning_tokens':20,'calls_without_usage':0}},'statuses':{'answered':1},'note':'SECRET_summary'}
    write(folder/'run.json',config); write(folder/'summary.json',summary)
    (folder/'rows.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    return folder,config,summary,rows


def qlora(tmp_path):
    # Synthetic schema-identical fixtures, not reported as real training.
    answers=[]; summary=[]
    adapter=b'test-weights-not-a-model'; facts=b'test-facts'
    m={'status':'evaluation_complete','document_id':'SAN-MAN-001','document_revision':'1.1','source_sha256':mod.PDF_SHA,'model':'HuggingFaceTB/SmolLM3-3B','model_revision':'c1f9e2cb15ec2191fafba9892e1db8bf986f3104','adapter_changed':True,'optimizer_steps':90,'initial_adapter_sha256':'a'*64,'trained_adapter_sha256':'b'*64,'adapter_file_sha256':mod.digest(adapter),'fact_file_sha256':mod.digest(facts),'evaluated_responses':68,'train_loss':1.2,'validation_loss':1.1,'train_examples':120,'validation_examples':12,'test_questions':17}
    for condition in mod.CONDITIONS:
        hit=True if condition.endswith('_rag') else None
        f1=.75 if condition.startswith('qlora_') else .25
        for i in range(17):
            subset='unseen_wording' if i<9 else 'heldout_fact'
            answers.append({'id':('wording_' if i<9 else 'fact_')+f'A{i:02d}','condition':condition,'subset':subset,'token_f1':f1,'exact_match':0,'latency_s':2.,'retrieval_hit_at_3':hit,'prediction':'SECRET_prediction','source_excerpt':'SECRET_excerpt'})
        for subset,n in [('all',17),('unseen_wording',9),('heldout_fact',8)]:
            summary.append({'condition':condition,'subset':subset,'n':n,'token_f1':f1,'exact_match':0.,'median_latency_s':2.,'retrieval_hit_at_3':1. if hit else None,'human_accuracy':None})
    data={'manifest.json':json.dumps(m).encode(),'evaluation_summary.json':json.dumps(summary).encode(),'all_answers.jsonl':'\n'.join(json.dumps(a) for a in answers).encode(),'trainer_log.json':json.dumps([{'step':1,'loss':2.,'SECRET':'SECRET_loss'},{'step':30,'eval_loss':1.1},{'step':90,'loss':.2}]).encode(),'adapter/adapter_model.safetensors':adapter,'fact_groups.jsonl':facts}
    return data


def zip_data(tmp_path,data):
    path=tmp_path/'san_qlora_results_test.zip'
    with zipfile.ZipFile(path,'w') as z:
        for name,raw in data.items(): z.writestr(name,raw)
    return path


def test_benchmark_metrics_and_redaction(tmp_path):
    directory,*_=benchmark(tmp_path)
    s=mod.benchmark_snapshot(directory)
    assert s.metrics['auto_pass_rate']==.5
    assert s.metrics['corpus.BROCADEG620.complex.pass_rate']==.5
    assert s.metrics['usage.total_tokens']==150 # reasoning is not added a second time
    assert s.metrics['usage.synthesis_model.calls']==1
    assert 'semantic_accuracy' not in s.metrics
    assert 'SECRET' not in json.dumps([s.params,s.metrics,s.artifacts])
    assert s.params['retrieval_configuration.profile']=='adaptive'
    assert s.params['complete_run'] is True


def test_retrieval_only_separate(tmp_path):
    d,*_=benchmark(tmp_path,retrieval=True)
    assert mod.benchmark_snapshot(d).experiment=='MaintiDoc - Retrieval'


def test_partial_run_and_snapshot_idempotence(tmp_path):
    d,c,s,rows=benchmark(tmp_path,complete=False)
    a=mod.benchmark_snapshot(d)
    assert a.metrics['recorded_fraction']==.5 and a.params['complete_run'] is False
    assert mod.benchmark_snapshot(d).fingerprint==a.fingerprint
    s['complete_run']=True
    write(d/'summary.json',s)
    with pytest.raises(ValueError,match='summary/checkpoint'):mod.benchmark_snapshot(d)


@pytest.mark.parametrize('mutation',['duplicate','foreign','summary_count','invalid_pass'])
def test_bad_benchmark_rejected(tmp_path,mutation):
    d,c,s,rows=benchmark(tmp_path)
    if mutation=='duplicate': rows[1]['id']=rows[0]['id']
    if mutation=='foreign': rows[1]['id']='S99'
    if mutation=='summary_count': s['auto_pass']=2
    if mutation=='invalid_pass': rows[1]['auto_pass']='false'
    write(d/'summary.json',s)
    (d/'rows.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    with pytest.raises(ValueError):mod.benchmark_snapshot(d)


def test_qlora_training_and_four_conditions(tmp_path):
    data=qlora(tmp_path)
    snaps=mod.qlora_snapshots(zip_data(tmp_path,data))
    assert len(snaps)==5 and len({s.fingerprint for s in snaps})==5
    assert snaps[0].history==[('loss',2.,1),('eval_loss',1.1,30),('loss',.2,90)]
    s=next(s for s in snaps if s.name=='qlora_rag')
    assert s.metrics['all.token_f1']==.75 and s.metrics['heldout_fact.n']==8
    assert s.metrics['all.retrieval_hit_at_3']==1.
    assert 'human_accuracy' not in s.metrics
    assert 'SECRET' not in json.dumps([s.params,s.metrics,s.artifacts])
    assert 'all.retrieval_hit_at_3' not in next(s for s in snaps if s.name=='base_closed').metrics


@pytest.mark.parametrize('mutation',['adapter_hash','facts_hash','untrained','missing_answer','wrong_summary','unpaired'])
def test_qlora_reject_invalid_evidence(tmp_path,mutation):
    data=qlora(tmp_path)
    if mutation=='adapter_hash':data['adapter/adapter_model.safetensors']=b'changed'
    if mutation=='facts_hash':data['fact_groups.jsonl']=b'changed'
    if mutation=='untrained':
        m=json.loads(data['manifest.json']); m['adapter_changed']=False; data['manifest.json']=json.dumps(m).encode()
    if mutation=='missing_answer':data['all_answers.jsonl']=b'\n'.join(data['all_answers.jsonl'].splitlines()[1:])
    if mutation=='wrong_summary':
        s=json.loads(data['evaluation_summary.json']);s[0]['token_f1']=.99;data['evaluation_summary.json']=json.dumps(s).encode()
    if mutation=='unpaired':
        rows=mod.jsonl(data['all_answers.jsonl']);rows[0]['id']='wording_Z99';data['all_answers.jsonl']='\n'.join(json.dumps(r) for r in rows).encode()
    with pytest.raises(ValueError):mod.qlora_snapshots(zip_data(tmp_path,data))


def test_qlora_directory_and_zip_same_snapshot(tmp_path):
    data=qlora(tmp_path)
    d=tmp_path/'extracted';d.mkdir()
    for name,raw in data.items():
        p=d/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    assert [s.fingerprint for s in mod.qlora_snapshots(d)]==[s.fingerprint for s in mod.qlora_snapshots(zip_data(tmp_path,data))]


class FakeClient:
    def __init__(self): self.runs=[];self.exp=None;self.fail=False
    def get_experiment_by_name(self,name):return self.exp
    def create_experiment(self,name,artifact_location):self.exp=SimpleNamespace(experiment_id='1');return '1'
    def search_runs(self,ids,filter_string):return [r for r in self.runs if r.tags['maintidoc_snapshot'] in filter_string]
    def create_run(self,eid,tags):
        r=SimpleNamespace(info=SimpleNamespace(run_id=str(len(self.runs)),status='RUNNING'),data=SimpleNamespace(params={},metrics={}),tags=tags,artifacts={})
        self.runs.append(r);return r
    def get_run(self,rid):return self.runs[int(rid)]
    def log_param(self,rid,k,v):self.get_run(rid).data.params[k]=v
    def log_metric(self,rid,k,v,step=0):self.get_run(rid).data.metrics[k]=v
    def log_artifact(self,rid,path):
        if self.fail:raise RuntimeError('write failure')
        self.get_run(rid).artifacts[Path(path).name]=Path(path).read_bytes()
    def list_artifacts(self,rid):return [SimpleNamespace(path=p) for p in self.get_run(rid).artifacts]
    def set_terminated(self,rid,status):self.get_run(rid).info.status=status


def test_mlflow_client_contract_and_dedup(tmp_path):
    d,*_=benchmark(tmp_path)
    snap=mod.benchmark_snapshot(d);c=FakeClient()
    assert mod.import_snapshot(c,snap,tmp_path)=='imported'
    assert mod.import_snapshot(c,snap,tmp_path)=='already imported'
    assert len(c.runs)==1 and c.runs[0].info.status=='FINISHED'
    assert b'SECRET' not in b''.join(c.runs[0].artifacts.values())


def test_failure_not_completed_and_retry(tmp_path):
    d,*_=benchmark(tmp_path)
    snap=mod.benchmark_snapshot(d);c=FakeClient();c.fail=True
    with pytest.raises(RuntimeError):mod.import_snapshot(c,snap,tmp_path)
    assert c.runs[0].info.status=='FAILED'
    c.fail=False
    assert mod.import_snapshot(c,snap,tmp_path)=='imported'
    assert len(c.runs)==2


def test_dry_run_without_mlflow(tmp_path,capsys):
    benchmark(tmp_path)
    assert mod.main(['--benchmark-root',str(tmp_path),'--dry-run'])==0
    assert '1 snapshots; 0 rejected' in capsys.readouterr().out
