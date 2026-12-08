"""Offline contract tests; no trained weights, database, UI, or API required."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import pytest
from experiments.san_qlora import demo


@pytest.fixture
def archive(tmp_path):
    root = tmp_path
    (root / 'adapter').mkdir()
    (root / 'adapter' / 'adapter_model.safetensors').write_bytes(b'test-only')
    facts = [{'id': f'F{i:02}', 'page': 3, 'evidence': ('LUN masking volumes initiateurs' if i == 0 else f'Autre sujet {i}')} for i in range(44)]
    (root / 'fact_groups.jsonl').write_text(''.join(json.dumps(f) + '\n' for f in facts))
    (root / 'evaluation_summary.json').write_text('[]')
    m = {'status': 'evaluation_complete', 'adapter_changed': True, 'optimizer_steps': 90, 'evaluated_responses': 68,
         'document_id': 'SAN-MAN-001', 'document_revision': '1.1', 'model': demo.MODEL,
         'model_revision': demo.REVISION, 'source_sha256': demo.PDF_SHA,
         'adapter_file_sha256': demo.sha(root / 'adapter' / 'adapter_model.safetensors'),
         'fact_file_sha256': demo.sha(root / 'fact_groups.jsonl')}
    d = {k: m[k] for k in ('model', 'model_revision', 'source_sha256', 'adapter_file_sha256', 'fact_file_sha256')}
    d.update(gguf_sha256='a'*64, ollama_model='maintidoc-san-qlora:'+'a'*12, quantization='Q8_0',
             evaluation_summary_sha256=demo.sha(root / 'evaluation_summary.json'))
    (root / 'manifest.json').write_text(json.dumps(m)); (root / 'deployment.json').write_text(json.dumps(d))
    return root, d, facts


def test_valid_artifact(archive):
    root, d, facts = archive
    assert demo.load_artifacts(root)[1:3] == (d, facts)


@pytest.mark.parametrize('path', ['adapter/adapter_model.safetensors', 'fact_groups.jsonl', 'evaluation_summary.json'])
def test_modified_file_rejected(archive, path):
    root, _, _ = archive
    (root / path).write_text('tampered')
    with pytest.raises(ValueError): demo.load_artifacts(root)


@pytest.mark.parametrize('row,expected', [((61,61),True),((61,60),False),((0,0),False),(None,False)])
def test_full_acl(row, expected):
    class DB:
        def execute(self, query, params):
            assert params == (['maintenance'], 'SAN-MAN-001', '1.1', demo.PDF_SHA)
            assert 'acl_groups' in query and 'sha256' in query
            return SimpleNamespace(fetchone=lambda:row)
    assert demo.full_san_access(DB(), {'id':'user', 'groups':['maintenance']}) == expected


def test_empty_identity_denied():
    assert not demo.full_san_access(None, {'groups':['maintenance']})
    assert not demo.full_san_access(None, {'id':'user', 'groups':[]})


@pytest.mark.parametrize('prefix', ['sha256-', 'sha256:'])
def test_match_ollama_digest(archive, prefix):
    _,d,_=archive
    demo.verify_installed(d, lambda *args, **kw:{'modelfile': '# FROM wrong\nFROM C:/blobs/'+prefix+'a'*64+'\n'})


def test_wrong_model_stops(archive):
    _,d,_=archive
    with pytest.raises(ValueError): demo.verify_installed(d, lambda *args, **kw:{'modelfile':'FROM C:/blobs/sha256-'+'b'*64})


def test_live_generation_uses_real_response_not_reference(archive):
    _,d,facts=archive
    seen=[]
    class Tokenizer:
        def apply_chat_template(self, messages, **kw):
            assert kw['enable_thinking'] is False
            return messages[1]['content']
        def encode(self, *a, **kw): return [1,2]
    def request(endpoint, data, **kw):
        seen.append(endpoint)
        if endpoint=='show': return {'modelfile':'FROM /blobs/sha256-'+'a'*64}
        assert data['raw'] and data['stream'] is False and data['model']==d['ollama_model']
        assert 'LUN masking volumes initiateurs' in data['prompt']
        return {'done':True,'response':'generated live','eval_count':9}
    answer, records, _, count=demo.generate('LUN masking', True, d, facts, Tokenizer(), request)
    assert answer=='generated live' and count==9 and records[0]['id']=='F00' and seen==['show','generate']


def test_no_match_abstains_without_generation(archive):
    _,d,facts=archive
    def request(endpoint, data, **kw):
        assert endpoint=='show'
        return {'modelfile':'FROM /blobs/sha256-'+'a'*64}
    answer, records, _, count=demo.generate('zzzzzzzz', True, d, facts, None, request)
    assert not records and count==0 and 'Aucun' in answer


def test_wrong_revision_rejected(archive):
    root, d, _ = archive
    d['model_revision']='wrong'
    (root/'deployment.json').write_text(json.dumps(d))
    with pytest.raises(ValueError): demo.load_artifacts(root)
