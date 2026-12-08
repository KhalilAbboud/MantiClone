"""Import the GGUF from your own downloaded Kaggle deployment archive."""
from pathlib import Path
import subprocess
from demo import ROOT, load_artifacts, sha, verify_installed


def main():
    _, d, _, _ = load_artifacts(ROOT)
    model_file = ROOT / 'san_qlora_q8.gguf'
    if d.get('gguf_file') != model_file.name or sha(model_file) != d['gguf_sha256']:
        raise ValueError('GGUF hash mismatch. Re-extract the correct Kaggle archive.')
    # Construct the local Modelfile ourselves; do not execute archive instructions.
    modelfile = ROOT / 'Modelfile'
    modelfile.write_text('FROM ./san_qlora_q8.gguf\nPARAMETER num_ctx 2048\nPARAMETER temperature 0\nPARAMETER num_predict 160\n', encoding='utf-8')
    subprocess.run(['ollama', 'create', d['ollama_model'], '-f', str(modelfile)], check=True)
    verify_installed(d)
    print('Verified local model:', d['ollama_model'])


if __name__ == '__main__':
    main()
