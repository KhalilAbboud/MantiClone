"""Pure offline tests; no Ollama, GPU, Streamlit, credentials or database."""
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import pytest
from experiments.san_qlora import playground as p


@pytest.fixture
def v2(tmp_path,monkeypatch):
    # Synthetic metadata with the same schema. Real archive smoke test is separate.
    docs=[{'doc_id':d,'equipment':p.SAN_EQUIPMENT if d=='SAN-MAN-001' else d,
           'sha256':p.SAN_SHA if d=='SAN-MAN-001' else p.BROCADE_SHA if d=='BROCADE-G620' else 'b'*64} for d in p.DOC_LABELS]
    facts=[]
    for d in docs:
        for i in range(p.DOC_COUNTS[d['doc_id']]):
            facts.append({'id':f"{d['doc_id']}-{i}",'doc_id':d['doc_id'],'equipment':d['equipment'],'location':'p. 5',
                          'source_sha256':d['sha256'],'evidence':'AL-01 orange chemin FC dégradé' if d['doc_id']=='SAN-MAN-001' and i==0 else f'Unrelated {i}'})
    m={'model':p.MODEL,'model_revision':p.REVISION,'status':'evaluation_complete','adapter_changed':True,'optimizer_steps':168,
       'evaluated_responses':108,'adapter_file_sha256':'a'*64,'source_passages_sha256':'c'*64}
    def save(n,data):
        (tmp_path/n).write_bytes(data); return hashlib.sha256(data).hexdigest()
    pins={}
    pins['fact_groups.jsonl']=save('fact_groups.jsonl','\n'.join(json.dumps(f) for f in facts).encode())
    pins['source_manifest.json']=save('source_manifest.json',json.dumps(docs).encode())
    pins['evaluation_summary.json']=save('evaluation_summary.json',b'[]')
    m.update(fact_file_sha256=pins['fact_groups.jsonl'],source_manifest_sha256=pins['source_manifest.json'])
    pins['manifest.json']=save('manifest.json',json.dumps(m).encode())
    d={'model':p.MODEL,'model_revision':p.REVISION,'experiment':'datacenter_qlora_v2','san_source_sha256':p.SAN_SHA,
       'gguf_sha256':p.V2_GGUF,'ollama_model':'maintidoc-datacenter-v2:'+p.V2_GGUF[:12],'quantization':'Q8_0',
       'evaluation_summary_sha256':pins['evaluation_summary.json']}
    d.update({k:m[k] for k in ('adapter_file_sha256','source_passages_sha256','source_manifest_sha256','fact_file_sha256')})
    save('deployment.json',json.dumps(d).encode())
    monkeypatch.setattr(p,'V2_PINS',pins)
    return tmp_path,p.load_v2(tmp_path)


def test_v2_no_gguf_or_adapter_needed(v2):
    root,exp=v2
    assert len(exp.facts)==105 and exp.version=='v2'
    assert not (root/'adapter').exists()

@pytest.mark.parametrize('name',list(p.V2_PINS))
def test_tampered_artifact_rejected(v2,name):
    root,_=v2; (root/name).write_text('tampered')
    with pytest.raises(ValueError,match='hash mismatch'): p.load_v2(root)


def test_tampered_deployment_rejected(v2):
    root,_=v2; d=json.loads((root/'deployment.json').read_text()); d['gguf_sha256']='a'*64
    (root/'deployment.json').write_text(json.dumps(d))
    with pytest.raises(ValueError,match='verified V2'): p.load_v2(root)


@pytest.mark.parametrize('address,user,allow,expected',[
    ('127.0.0.1',{'id':'tech','groups':['maintenance']},'tech',True),
    ('localhost',{'id':'tech','groups':['maintenance']},' tech , other ',True),
    ('0.0.0.0',{'id':'tech','groups':['maintenance']},'tech',False),
    (None,{'id':'tech','groups':['maintenance']},'tech',False),
    ('127.0.0.1',{'id':'other','groups':['maintenance']},'tech',False),
    ('127.0.0.1',{'id':'tech','groups':['viewer']},'tech',False),
    ('127.0.0.1',{'id':'tech','groups':['maintenance']},'',False),
])
def test_operator_gate(address,user,allow,expected):
    assert p.operator_allowed(user,address,allow) is expected


@pytest.mark.parametrize('san,brocade,expected', [((44,44),(221,221),8),((44,44),(221,220),7),((44,43),(221,221),0),((0,0),(221,221),0)])
def test_acl(san,brocade,expected):
    class DB:
        def execute(self,sql,params):
            assert 'acl_groups' in sql and 'sha256' in sql
            if params[1]=='SAN-MAN-001':
                assert params[2:]==(p.SAN_SHA,'1.1'); row=san
            else:
                assert params[1:]==('BROCADEG620',p.BROCADE_SHA); row=brocade
            return SimpleNamespace(fetchone=lambda:row)
    @contextmanager
    def connect(): yield DB()
    assert len(p.permissions({'id':'tech','groups':['maintenance']},connect,'127.0.0.1','tech'))==expected


def test_db_failure_denied():
    def fail(): raise RuntimeError('offline')
    assert p.permissions({'id':'tech','groups':['maintenance']},fail,'localhost','tech')==set()


@pytest.mark.parametrize('kw',[{'k':0},{'num_ctx':999},{'num_predict':0},{'temperature':float('nan')},{'temperature':2},{'think':1},{'rag':'true'}])
def test_invalid_settings(kw):
    with pytest.raises(ValueError): p.Settings(**kw)


def test_alarm_normalization_and_scope(v2):
    _,exp=v2
    rows=p.retrieve('AL01',exp.facts,'SAN-MAN-001',3)
    assert rows[0]['evidence']=='AL-01 orange chemin FC dégradé'
    assert not p.retrieve('AL01',exp.facts,'NVIDIA-XID',3)


def fake_request(exp,seen,reply=None):
    def request(endpoint,data,**kwargs):
        seen.append((endpoint,data))
        if endpoint=='show': return {'modelfile':'FROM /blobs/sha256-'+exp.deployment['gguf_sha256']+'\n'}
        return reply or {'done':True,'done_reason':'stop','message':{'content':'Live answer'},'eval_count':13}
    return request


def test_chat_uses_prompt_and_settings(v2):
    _,exp=v2; seen=[]
    out=p.generate(exp,'AL01','SAN-MAN-001',p.Settings(k=4,temperature=.2),{'SAN-MAN-001'},fake_request(exp,seen))
    assert out['answer']=='Live answer' and out['tokens']==13 and out['status']=='complete'
    assert [x[0] for x in seen]==['show','chat']
    data=seen[1][1]
    assert data['think'] is False and data['stream'] is False and data['keep_alive']==0
    assert data['messages'][0]['content']==p.V2_SYSTEM
    assert '[SAN-LAB 2000, fictional simulator, revision 1.1] AL01' in data['messages'][1]['content']
    assert 'chemin FC dégradé' in data['messages'][1]['content'] and data['options']['temperature']==.2
    assert len(data['messages'])==2


def test_thinking_on_removes_no_think(v2):
    _,exp=v2; seen=[]
    p.generate(exp,'AL01','SAN-MAN-001',p.Settings(rag=False,think=True,num_predict=512),{'SAN-MAN-001'},fake_request(exp,seen))
    data=seen[1][1]
    assert data['think'] is True and '/no_think' not in data['messages'][0]['content']
    assert 'Reference excerpts' not in data['messages'][1]['content']


def test_denied_source_no_network(v2):
    _,exp=v2
    with pytest.raises(PermissionError): p.generate(exp,'x','BROCADE-G620',p.Settings(),{'SAN-MAN-001'},lambda *a,**kw:pytest.fail('network'))


def test_no_match_abstains_without_network(v2):
    _,exp=v2
    result=p.generate(exp,'zzzzzzzzz','SAN-MAN-001',p.Settings(),{'SAN-MAN-001'},lambda *a,**kw:pytest.fail('network'))
    assert result['status']=='abstained'


def test_model_mismatch_stops(v2):
    _,exp=v2
    with pytest.raises(ValueError,match='does not match'):
        p.generate(exp,'AL01','SAN-MAN-001',p.Settings(),{'SAN-MAN-001'},lambda *a,**kw:{'modelfile':'FROM /blobs/sha256-'+'b'*64})


def test_empty_final_answer(v2):
    _,exp=v2
    with pytest.raises(ValueError,match='No final answer'):
        p.generate(exp,'AL01','SAN-MAN-001',p.Settings(),{'SAN-MAN-001'},fake_request(exp,[],{'done':True,'message':{'content':'','thinking':'thinking'}}))


def test_length_truncation_labeled(v2):
    _,exp=v2
    r=p.generate(exp,'AL01','SAN-MAN-001',p.Settings(),{'SAN-MAN-001'},fake_request(exp,[],{'done':True,'done_reason':'length','message':{'content':'partial'}}))
    assert r['status']=='truncated'


def test_prompt_budget_never_silently_overfills(v2):
    _,exp=v2
    rec=dict(exp.facts[0],evidence='a'*3000)
    assert p.pack(exp,'AL01','SAN-MAN-001',[rec],p.Settings())==[]
    with pytest.raises(ValueError,match='context budget'):
        p.pack(exp,'é'*700,'SAN-MAN-001',[],p.Settings(num_predict=1024))


def test_compare_shared_san_and_independent_requests(v2):
    _,exp=v2; seen=[]
    v1=p.Experiment('v1',exp.root,{},dict(exp.deployment),[f for f in exp.facts if f['doc_id']=='SAN-MAN-001'],[],{'SAN-MAN-001':{'equipment':p.SAN_EQUIPMENT}})
    out=p.compare(v1,exp,'AL01',p.Settings(),{'SAN-MAN-001'},fake_request(exp,seen))
    assert out['v1']['records']==out['v2']['records'] and out['v1']['records']
    chats=[data for endpoint,data in seen if endpoint=='chat']
    assert len(chats)==2 and all(len(d['messages'])==2 and d['think'] is False for d in chats)
    assert chats[0]['messages'][0]['content']==p.SAN_SYSTEM
    assert chats[1]['messages'][0]['content']==p.V2_SYSTEM


def test_app_patch_idempotent_and_fail_closed():
    from _installer_fixtures import step9f_playground as installer
    # Syntax-valid skeleton with the exact upstream anchors.
    text='''if True:\n    labels = ["Fine-tuning SAN"] if san_demo_enabled else []\n    if True:\n        try:\n'''+installer.OLD+'\n'
    updated=installer.patch(text)
    assert installer.NEW in updated and installer.patch(updated)==updated
    with pytest.raises(ValueError): installer.patch(text.replace('render_san_demo(user, connect)','other()'))


def test_tab_expectations_only_label_changes():
    from _installer_fixtures.step9f_playground import patch_tab_test
    text="a = ['Chat', 'Tickets', 'Fine-tuning SAN']\nb = ['Fine-tuning SAN', 'MLflow']\nc = ['Fine-tuning SAN']\n"
    updated=patch_tab_test(text)
    assert updated==text.replace("'Fine-tuning SAN'","'Fine-tuning'")
    assert patch_tab_test(updated)==updated
    with pytest.raises(ValueError): patch_tab_test("x = ['Fine-tuning SAN']")


@pytest.mark.parametrize('groups,current,expected',[(['maintenance'],['maintenance'],True),(['maintenance'],['viewer'],False),(['maintenance'],None,False)])
def test_current_login_groups(groups,current,expected):
    assert p.current_identity({'id':'tech','groups':groups},lambda:{'tech':current}) is expected


def test_explicit_code_reserved_in_compound_query(v2):
    _,exp=v2
    facts=[dict(exp.facts[0],evidence='AL-01 orange chemin FC dégradé')]
    facts += [dict(exp.facts[i],evidence=f'modifier le zoning production autorisation {i}') for i in range(1,10)]
    assert facts[0] in p.retrieve('AL01 modifier zoning production autorisation',facts,'SAN-MAN-001',3)
