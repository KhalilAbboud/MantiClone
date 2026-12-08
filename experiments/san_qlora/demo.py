"""Optional local academic experiment. Never invoked by the production agent."""
import hashlib
import json
import math
import re
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parent / 'artifacts'
PDF_SHA = 'caec09fa5cadf68924ac1c75194498aaa9329d8c5e5cf1071939b3b50002b3f9'
MODEL = 'HuggingFaceTB/SmolLM3-3B'
REVISION = 'c1f9e2cb15ec2191fafba9892e1db8bf986f3104'
SYSTEM = ('Tu réponds en français aux questions sur le manuel pédagogique fictif SAN-LAB 2000 (SAN-MAN-001). '
          'Réponds avec précision et concision. Si les informations sont insuffisantes, indique-le. '
          'Si des extraits sont fournis, appuie-toi sur eux. Ne présente pas ce manuel comme une notice constructeur réelle. '
          'Ne propose aucune action externe non autorisée. /no_think')
STOP = set('le la les un une des de du d l au aux a est sont et en sur dans pour que quel quelle quelles quels il elle ce cet cette ces se par avec faut comment selon quoi dont son sa ses'.split())


def full_san_access(conn, user):
    groups = user.get('groups')
    if not user.get('id') or not isinstance(groups, (tuple, list)) or not groups:
        return False
    row = conn.execute('SELECT count(*), count(*) FILTER (WHERE e.acl_groups && %s::text[]) '
                       'FROM elements e JOIN documents d ON d.document_id=e.document_id AND d.revision=e.revision '
                       'WHERE d.document_id=%s AND d.revision=%s AND d.sha256=%s',
                       (list(groups), 'SAN-MAN-001', '1.1', PDF_SHA)).fetchone()
    return bool(row and row[0] > 0 and row[0] == row[1])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_artifacts(root=ROOT):
    root = Path(root)
    m = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    d = json.loads((root / 'deployment.json').read_text(encoding='utf-8'))
    if not (m.get('status') == 'evaluation_complete' and m.get('adapter_changed') is True
            and m.get('optimizer_steps', 0) > 0 and m.get('evaluated_responses') == 68
            and m.get('document_id') == 'SAN-MAN-001' and m.get('document_revision') == '1.1'):
        raise ValueError('Incomplete training evidence')
    for key, value in [('model', MODEL), ('model_revision', REVISION), ('source_sha256', PDF_SHA)]:
        if m.get(key) != value or d.get(key) != value:
            raise ValueError('Wrong source or model revision')
    for key, path in [('adapter_file_sha256', root / 'adapter' / 'adapter_model.safetensors'),
                      ('fact_file_sha256', root / 'fact_groups.jsonl')]:
        if d.get(key) != m.get(key) or sha(path) != m.get(key):
            raise ValueError('Artifact hash mismatch')
    if sha(root / 'evaluation_summary.json') != d.get('evaluation_summary_sha256'):
        raise ValueError('Metrics hash mismatch')
    digest = d.get('gguf_sha256', '')
    if not re.fullmatch(r'[a-f0-9]{64}', digest) or d.get('ollama_model') != 'maintidoc-san-qlora:' + digest[:12]:
        raise ValueError('Invalid deployment identity')
    if d.get('quantization') != 'Q8_0':
        raise ValueError('Unexpected quantization')
    facts = [json.loads(line) for line in (root / 'fact_groups.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(facts) != 44 or len({f['id'] for f in facts}) != 44:
        raise ValueError('Unexpected fact groups')
    summary = json.loads((root / 'evaluation_summary.json').read_text(encoding='utf-8'))
    return m, d, facts, summary


def words(text):
    text = unicodedata.normalize('NFKD', text.lower())
    return [w for w in re.findall(r'[a-z0-9]+', ''.join(c for c in text if not unicodedata.combining(c))) if w not in STOP]


def retrieve(question, facts):
    docs = [Counter(words(f['evidence'])) for f in facts]
    lengths = [sum(doc.values()) for doc in docs]
    avg = statistics.mean(lengths)
    df = Counter(w for doc in docs for w in doc)
    scores = []
    for i, doc in enumerate(docs):
        score = sum(math.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5)) * doc[w] * 2.5 /
                    (doc[w] + 1.5 * (.25 + .75 * lengths[i] / avg)) for w in set(words(question)) if w in doc)
        scores.append((score, i))
    return [facts[i] for score, i in sorted(scores, key=lambda x: (-x[0], facts[x[1]]['id']))[:3] if score > 0]


def post(endpoint, data, timeout=120):
    # Fixed local endpoint; never pass credentials or use external provider fallback.
    if endpoint not in ('show', 'generate'):
        raise ValueError('Unexpected endpoint')
    req = Request('http://127.0.0.1:11434/api/' + endpoint, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def verify_installed(deployment, request=post):
    data = request('show', {'model': deployment['ollama_model']}, timeout=15)
    # The Ollama FROM blob is the imported single-file GGUF digest.
    actual = re.search(r'^\s*FROM\s+.*?sha256[-:]([a-f0-9]{64})(?:["\s]|$)', data.get('modelfile', ''), re.M)
    if not actual or actual[1] != deployment['gguf_sha256']:
        raise ValueError('Imported model does not match the exported GGUF')


def generate(question, grounded, deployment, facts, tokenizer, request=post):
    question = question.strip()
    if not question or len(question) > 700:
        raise ValueError('Question must contain 1-700 characters')
    verify_installed(deployment, request)
    records = retrieve(question, facts) if grounded else []
    if grounded and not records:
        return 'Aucun extrait pertinent. Reformulez la question.', [], 0.0, 0
    context = '\n\n'.join(f"[SAN-MAN-001 p. {f['page']}] {f['evidence']}" for f in records)
    user = f'Extraits du manuel :\n{context}\n\nQuestion : {question}' if context else f'Question : {question}'
    prompt = tokenizer.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if len(tokenizer.encode(prompt, add_special_tokens=False)) > 512:
        raise ValueError('Prompt exceeds the original experimental budget')
    t = time.perf_counter()
    result = request('generate', {'model': deployment['ollama_model'], 'prompt': prompt, 'raw': True, 'stream': False,
                                  'options': {'temperature': 0, 'num_ctx': 2048, 'num_predict': 160}, 'keep_alive': '5m'})
    answer = result.get('response', '')
    if result.get('done') is not True or not isinstance(answer, str) or not answer.strip():
        raise ValueError('Empty or incomplete model response')
    return answer.strip(), records, time.perf_counter() - t, int(result.get('eval_count', 0))


def render(user, connect):
    import streamlit as st
    # This adapter can memorize the entire manual: require full revision access,
    # not just access to any one document element. Recheck before each rerun.
    try:
        with connect() as conn:
            allowed = full_san_access(conn, user)
    except Exception:
        allowed = False
    if not allowed:
        st.info('Accès à la totalité du manuel SAN 1.1 requis.')
        return
    st.subheader('Expérience SAN — SmolLM3-3B / QLoRA')
    st.caption('Démonstration locale de recherche, sans Groq, sans MCP ni création de ticket. Ne pas utiliser pour une intervention réelle.')
    try:
        m, d, facts, summary = load_artifacts()
    except Exception:
        st.info('Importez l’archive Kaggle dans experiments/san_qlora/artifacts/.')
        return
    st.text(f"Base : {MODEL}\nÉtapes d'optimisation : {m['optimizer_steps']}\nSHA-256 adaptateur : {m['adapter_file_sha256']}\nModèle local : {d['ollama_model']}")
    rows = [{'Configuration': r['condition'], 'F1 lexical': r['token_f1'], 'EM': r['exact_match']} for r in summary if r['subset'] == 'all']
    st.dataframe(rows, hide_index=True)
    st.caption('Résultats archivés du notebook NF4 ; F1 lexical, pas exactitude factuelle. Le modèle GGUF Q8 est un export distinct à tester.')
    for name in ('loss_curves.png', 'comparison_f1.png'):
        if (ROOT / name).is_file():
            st.image(str(ROOT / name))
    with st.form('san_qlora_demo'):
        q = st.text_area('Question SAN', 'Que contrôle précisément le LUN masking ?', max_chars=700)
        grounded = st.checkbox('Recherche locale sur les extraits SAN', value=True)
        go = st.form_submit_button('Générer avec le modèle fine-tuné')
    if go:
        try:
            from transformers import AutoTokenizer
            with st.spinner('Inférence locale…'):
                tokenizer = AutoTokenizer.from_pretrained(ROOT / 'adapter', local_files_only=True, trust_remote_code=False)
                answer, records, seconds, tokens = generate(q, grounded, d, facts, tokenizer)
            st.text(answer)
            st.caption(f'Inférence locale : {seconds:.1f} s, {tokens} tokens générés')
            for record in records:
                with st.expander(f"Extrait récupéré — SAN-MAN-001 p.{record['page']}"):
                    st.text(record['evidence'])
        except Exception as exc:
            st.error(f'Inférence non confirmée : {type(exc).__name__}. Vérifiez l’import Ollama et les fichiers locaux.')
