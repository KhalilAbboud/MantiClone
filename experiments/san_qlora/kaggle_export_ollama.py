# Paste this entire cell AFTER the completed SAN QLoRA notebook.
# Exports the selected adapter, merged into the exact base model, without retraining.
import gc, hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from IPython.display import FileLink, display
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


export_dir = Path(EXPORT).resolve()
run_base = Path(RUN_BASE).resolve()
training = json.loads((export_dir / 'manifest.json').read_text(encoding='utf-8'))
assert training['status'] == 'evaluation_complete', 'Finish the evaluation cell first.'
assert training['adapter_changed'] is True and training['optimizer_steps'] > 0
assert training['model'] == MODEL_ID and training['model_revision'] == MODEL_REVISION
assert training['source_sha256'] == PDF_SHA256
assert file_sha(export_dir / 'adapter' / 'adapter_model.safetensors') == training['adapter_file_sha256']
# Save the original experiment first; the merge/export is a distinct deployment artifact.
os.chdir(run_base)
display(FileLink(Path(final_zip).name, result_html_prefix='Download original results: '))

archive = run_base / f'san_qlora_demo_{RUN_ID}.zip'
assert not archive.exists(), 'Demo archive already exists. Download it or use a new filename.'
# CPU merge needs approximately 8-12 GiB available RAM, plus disk for the FP16
# checkpoint and GGUF. Never merge into the notebook's 4-bit training model.
with tempfile.TemporaryDirectory(prefix='san_export_', dir='/tmp') as tmp:
    temp = Path(tmp)
    merged_dir = temp / 'merged'
    converter = temp / 'llama.cpp'
    gguf = temp / 'san_qlora_q8.gguf'
    assert shutil.disk_usage(temp).free > 12 * 1024**3, 'Free at least 12 GiB of temporary disk space.'
    assert shutil.disk_usage(run_base).free > 4 * 1024**3, 'Free at least 4 GiB for the download archive.'
    cpu_base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float16,
        device_map={'': 'cpu'}, low_cpu_mem_usage=True,
        trust_remote_code=False, local_files_only=True)
    adapted = PeftModel.from_pretrained(cpu_base, str(export_dir / 'adapter'), is_trainable=False)
    merged = adapted.merge_and_unload(safe_merge=True)
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size='2GB')
    tok = AutoTokenizer.from_pretrained(export_dir / 'adapter', local_files_only=True, trust_remote_code=False)
    tok.save_pretrained(merged_dir)
    del merged, adapted, cpu_base, tok
    gc.collect()
    # b5854 was used for published SmolLM3 GGUF conversions. No CUDA compilation.
    subprocess.run(['git', 'clone', '--depth', '1', '--branch', 'b5854',
                    'https://github.com/ggml-org/llama.cpp.git', str(converter)], check=True)
    # The converter uses its local gguf-py; keep the training stack unchanged.
    subprocess.run([sys.executable, str(converter / 'convert_hf_to_gguf.py'),
                    str(merged_dir), '--outtype', 'q8_0', '--outfile', str(gguf)], check=True)
    shutil.rmtree(merged_dir)  # Reclaim disk before packaging the GGUF.
    with gguf.open('rb') as f:
        assert f.read(4) == b'GGUF', 'Invalid GGUF export'
    sha = file_sha(gguf)
    deployment = {
        'model': MODEL_ID, 'model_revision': MODEL_REVISION,
        'source_sha256': PDF_SHA256,
        'adapter_file_sha256': training['adapter_file_sha256'],
        'fact_file_sha256': training['fact_file_sha256'],
        'evaluation_summary_sha256': file_sha(export_dir / 'evaluation_summary.json'),
        'gguf_file': gguf.name, 'gguf_sha256': sha,
        'quantization': 'Q8_0', 'converter_release': 'b5854',
        'ollama_model': 'maintidoc-san-qlora:' + sha[:12],
    }
    # No cached base weights or checkpoints are included. The model is not compressed twice.
    partial = archive.with_suffix('.zip.partial')
    try:
        with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for path in sorted(export_dir.rglob('*')):
                if path.is_file():
                    z.write(path, path.relative_to(export_dir).as_posix())
            z.write(gguf, gguf.name)
            z.writestr('deployment.json', json.dumps(deployment, indent=2))
            z.writestr('Modelfile', 'FROM ./san_qlora_q8.gguf\nPARAMETER num_ctx 2048\nPARAMETER temperature 0\nPARAMETER num_predict 160\n')
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
print('Deployment archive:', archive, '| GiB:', round(archive.stat().st_size / 1024**3, 2))
print('Ollama model:', deployment['ollama_model'])
display(FileLink(archive.name, result_html_prefix='Download local SAN demo: '))
