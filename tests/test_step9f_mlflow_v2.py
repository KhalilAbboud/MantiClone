"""Offline contract tests using synthetic artifacts; no MLflow or model required."""
import copy
import importlib.util
import json
import statistics
import sys
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

path = Path(__file__).resolve().parents[1] / 'eval' / 'import_datacenter_mlflow.py'
spec = importlib.util.spec_from_file_location('maintidoc_mlflow_v2', path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def encode(x):
    return json.dumps(x, ensure_ascii=False).encode('utf-8')


def lines(x):
    return b'\n'.join(encode(r) for r in x)+b'\n'


def load_rows(raw):
    return [json.loads(r) for r in raw.splitlines()]


@pytest.fixture
def artifacts():
    # Counts mirror the V2 schema, but the text, scores and weights are synthetic.
    src = [{'doc_id':d,'split':s,'sha256':mod.SAN_SHA if d=='SAN-MAN-001' else 'b'*64,
            'passages':1,'filename':'SECRET_filename.pdf'} for d,s in mod.SOURCES.items()]
    facts, train, val, test = [],[],[],[]
    def fact(g,d,split):
        facts.append({'id':g,'doc_id':d,'split':split,'evidence':'SECRET_evidence'})
    def row(g,d,ident,**extra):
        return {'id':ident,'doc_id':d,'group':g,'chunk_id':g,'question':'SECRET_question_'+ident,
                'answer':'alpha beta SECRET_reference',**extra}
    for i in range(30):
        g=f'A{i:02d}'; fact(g,'SAN-MAN-001','train')
        train.extend(row(g,'SAN-MAN-001',f'{g}-{j}') for j in range(4))
        if i<9: test.append(row(g,'SAN-MAN-001','wording_'+g,subset='unseen_wording'))
    i=0
    for d,n in mod.TRAIN_COUNTS.items():
        if d=='SAN-MAN-001': continue
        for _ in range(n//2):
            g=f'qa-{i:024x}'; i+=1; fact(g,d,'train')
            train.extend(row(g,d,f'{g}-{j}') for j in range(2))
    for i in range(6):
        g=f'V{i:02d}';fact(g,'SAN-MAN-001','validation')
        val.extend(row(g,'SAN-MAN-001',f'{g}-{j}') for j in range(2))
    for i in range(8):
        g=f'T{i:02d}';fact(g,'SAN-MAN-001','test')
        test.append(row(g,'SAN-MAN-001',f'fact_{g}_1',subset='heldout_fact'))
    for i in range(51,61):
        g=f'qa-{i:024x}';fact(g,'BROCADE-G620','test')
        test.append(row(g,'BROCADE-G620',f'fact_{g}_1',subset='heldout_document'))
    retrieval=[{'id':r['id'],'target':r['chunk_id'],'retrieved_ids':[r['chunk_id']] if i%2==0 else [],'hit_at_3':i%2==0} for i,r in enumerate(test)]
    answers, summaries=[],[]
    for condition in mod.CONDITIONS:
        group=[]
        for t,ret in zip(test,retrieval):
            rag=condition.endswith('_rag');prediction='alpha' if condition.startswith('qlora_') else 'nothing SECRET_prediction'
            em,f1=mod.lexical_metrics(prediction,t['answer'])
            group.append({'id':t['id'],'group':t['group'],'subset':t['subset'],'condition':condition,'reference_document':t['doc_id'],
                          'question':t['question'],'reference':t['answer'],'prediction':prediction,'source_excerpt':'SECRET_excerpt',
                          'exact_match':em,'token_f1':f1,'latency_s':2.0,'generated_tokens':3,
                          'retrieved_ids':ret['retrieved_ids'] if rag else [],'retrieval_hit_at_3':ret['hit_at_3'] if rag else None})
        answers.extend(group)
        for subset in ('all',*mod.SUBSETS):
            selected=[r for r in group if subset=='all' or r['subset']==subset]
            summaries.append({'condition':condition,'subset':subset,'n':len(selected),'exact_match':0,
                              'token_f1':statistics.mean(r['token_f1'] for r in selected),'median_latency_s':2.,
                              'retrieval_hit_at_3':statistics.mean(int(r['retrieval_hit_at_3']) for r in selected) if rag else None,
                              'human_accuracy':None})
    raw={'source_manifest.json':encode(src),'source_passages.jsonl':lines([{'doc_id':d,'text':'SECRET_passage'} for d in mod.SOURCES]),
         'fact_groups.jsonl':lines(facts),'train.jsonl':lines(train),'validation.jsonl':lines(val),'test.jsonl':lines(test),
         'retrieval.jsonl':lines(retrieval),'all_answers.jsonl':lines(answers),'evaluation_summary.json':encode(summaries),
         'adapter/adapter_model.safetensors':b'test-only SECRET_weights',
         'training_metrics.json':encode({'train_loss':.5,'eval_loss':1.0,'train_runtime':99.}),
         'trainer_log.json':encode([{'step':1,'loss':2.},{'step':56,'epoch':1,'eval_loss':1.},
                                   {'step':112,'epoch':2,'eval_loss':1.2},{'step':168,'epoch':3,'eval_loss':1.4},
                                   {'step':168,'epoch':3,'eval_loss':1.}])}
    m={'status':'evaluation_complete','experiment':'datacenter_qlora_v2','model':mod.MODEL,'model_revision':mod.REVISION,
       'san_source_sha256':mod.SAN_SHA,'source_count':8,'train_examples':222,'validation_examples':12,
       'test_questions':27,'approved_extra_qa':61,'evaluated_responses':108,'test_subsets':mod.SUBSETS,
       'group_counts':{'train':81,'validation':6,'test':18},'independent_document_test':True,'adapter_changed':True,
       'initial_adapter_sha256':'a'*64,'trained_adapter_sha256':'b'*64,'human_review_status':'pending',
       'optimizer_steps':168,'train_loss':.5,'validation_loss':1.,'peak_allocated_gib':4.,'trainable_fraction':.01,
       'trainable_parameters':30,'total_parameters':3000,'reviewed_qa_sha256':'c'*64,'epochs':3,
       'seed':42,'max_seq_len':1024,'max_new_tokens':192,'learning_rate':.0001,'lora_r':16,'lora_alpha':32,
       'gradient_accumulation':4,'retrieval_k':3,'untrusted':'SECRET_manifest'}
    for key,name in [('source_manifest_sha256','source_manifest.json'),('source_passages_sha256','source_passages.jsonl'),
                     ('fact_file_sha256','fact_groups.jsonl'),('adapter_file_sha256','adapter/adapter_model.safetensors')]:
        m[key]=mod.digest(raw[name])
    raw['manifest.json']=encode(m)
    return raw


def archive(tmp_path, raw, name='results.zip'):
    p=tmp_path/name
    with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n,data in raw.items(): z.writestr(n,data)
    return p


def change(raw,name,fn,jsonl=False):
    obj=load_rows(raw[name]) if jsonl else json.loads(raw[name])
    fn(obj)
    raw[name]=lines(obj) if jsonl else encode(obj)


def test_valid_and_redacted(tmp_path,artifacts):
    p=archive(tmp_path,artifacts)
    s=mod.build_snapshots(p)
    assert len(s)==5 and [r.name for r in s[1:]]==list(mod.CONDITIONS)
    assert s[0].metrics['best_epoch']==1 and s[0].metrics['last_epoch_eval_loss']==1.4
    assert ('eval_loss',1.4,168) in s[0].history and ('restored_eval_loss',1.,168) in s[0].history
    assert s[-1].metrics['all.n']==27 and s[-1].metrics['heldout_document.n']==10
    assert s[-1].metrics['all.f1_improved_n']==27
    assert 'all.retrieval_hit_at_3' not in s[1].metrics
    assert s[-1].params['human_review_status']=='pending'
    assert s[-1].params['reviewed_qa_hash_verified'] is False
    assert all('SECRET' not in json.dumps(vars(x)) for x in s)
    assert len(set(x.fingerprint for x in s))==5
    assert [x.fingerprint for x in s]==[x.fingerprint for x in mod.build_snapshots(p)]


@pytest.mark.parametrize('name',['source_manifest.json','source_passages.jsonl','fact_groups.jsonl','adapter/adapter_model.safetensors'])
def test_tampered_artifact_rejected(tmp_path,artifacts,name):
    artifacts[name]+=b'x'
    with pytest.raises(mod.ArchiveError,match='artifact hash mismatch'):
        mod.build_snapshots(archive(tmp_path,artifacts))


@pytest.mark.parametrize('name',['all_answers.jsonl','trainer_log.json','adapter/adapter_model.safetensors'])
def test_missing_member_rejected(tmp_path,artifacts,name):
    artifacts.pop(name)
    with pytest.raises(mod.ArchiveError,match='missing, duplicate or oversized'):
        mod.build_snapshots(archive(tmp_path,artifacts))


def test_duplicate_member_rejected(tmp_path,artifacts):
    p=archive(tmp_path,artifacts)
    with pytest.warns(UserWarning):
        with zipfile.ZipFile(p,'a') as z: z.writestr('manifest.json',artifacts['manifest.json'])
    with pytest.raises(mod.ArchiveError,match='duplicate'):
        mod.build_snapshots(p)


@pytest.mark.parametrize('key,value',[('experiment','san_v1'),('source_count',9),('adapter_changed',False),('evaluated_responses',107),('human_review_status','complete')])
def test_wrong_manifest(tmp_path,artifacts,key,value):
    change(artifacts,'manifest.json',lambda m:m.update({key:value}))
    with pytest.raises(mod.ArchiveError): mod.build_snapshots(archive(tmp_path,artifacts))


def test_heldout_document_leakage(tmp_path,artifacts):
    change(artifacts,'train.jsonl',lambda r:r[0].update(group='qa-'+f'{51:024x}',doc_id='BROCADE-G620'),True)
    with pytest.raises(mod.ArchiveError): mod.build_snapshots(archive(tmp_path,artifacts))


def test_duplicate_test_question_identity(tmp_path,artifacts):
    change(artifacts,'test.jsonl',lambda r:r.__setitem__(1,r[0]),True)
    with pytest.raises(mod.ArchiveError,match='duplicate'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_train_test_question_overlap(tmp_path,artifacts):
    q=load_rows(artifacts['test.jsonl'])[0]['question']
    change(artifacts,'train.jsonl',lambda r:r[0].update(question=q),True)
    with pytest.raises(mod.ArchiveError,match='exact question leakage'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_wrong_lexical_metrics(tmp_path,artifacts):
    change(artifacts,'all_answers.jsonl',lambda r:r[0].update(token_f1=1.),True)
    with pytest.raises(mod.ArchiveError,match='lexical metric/prediction mismatch'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_wrong_summary(tmp_path,artifacts):
    change(artifacts,'evaluation_summary.json',lambda r:r[0].update(token_f1=1.))
    with pytest.raises(mod.ArchiveError,match='evaluation summary mismatch'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_unpaired_evaluation(tmp_path,artifacts):
    change(artifacts,'all_answers.jsonl',lambda r:r.__setitem__(1,copy.deepcopy(r[0])),True)
    with pytest.raises(mod.ArchiveError,match='duplicate'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_retrieval_mismatch(tmp_path,artifacts):
    change(artifacts,'retrieval.jsonl',lambda r:r[0].update(hit_at_3=False),True)
    with pytest.raises(mod.ArchiveError,match='invalid retrieval result'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_restored_loss_separation(tmp_path,artifacts):
    change(artifacts,'trainer_log.json',lambda r:r[-1].update(eval_loss=1.4))
    with pytest.raises(mod.ArchiveError,match='restored checkpoint loss mismatch'): mod.build_snapshots(archive(tmp_path,artifacts))


def test_dry_run_has_no_writes(tmp_path,artifacts,capsys):
    p=archive(tmp_path,artifacts)
    before=set(tmp_path.iterdir()); b=p.read_bytes()
    assert mod.main(['--results',str(p),'--dry-run'])==0
    assert '5 validated snapshots' in capsys.readouterr().out
    assert set(tmp_path.iterdir())==before and p.read_bytes()==b


def test_existing_writer_contract(tmp_path,artifacts,monkeypatch,capsys):
    p=archive(tmp_path,artifacts)
    called=[]; store=tmp_path/'tracking'
    old=ModuleType('import_mlflow');old.STORE=store
    old.import_snapshot=lambda client,snapshot,root:(called.append((client,snapshot,root)) or 'imported')
    tracking=ModuleType('mlflow.tracking'); tracking.MlflowClient=lambda **kw:SimpleNamespace(**kw)
    parent=ModuleType('mlflow');parent.tracking=tracking
    monkeypatch.setitem(sys.modules,'import_mlflow',old)
    monkeypatch.setitem(sys.modules,'mlflow',parent)
    monkeypatch.setitem(sys.modules,'mlflow.tracking',tracking)
    assert mod.main(['--results',str(p)])==0
    assert len(called)==5 and all(root==store/'artifacts' for _,_,root in called)
    assert called[0][0].tracking_uri=='sqlite:///'+(store/'tracking.db').as_posix()
    assert capsys.readouterr().out.count('imported:')==5


def test_bad_archive_does_not_open_writer(tmp_path,artifacts,monkeypatch):
    artifacts.pop('all_answers.jsonl')
    monkeypatch.setitem(sys.modules,'import_mlflow',None)
    assert mod.main(['--results',str(archive(tmp_path,artifacts))])==1
