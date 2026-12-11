# Local SAN fine-tuning demonstration

> Historical V1 import instructions. The current V1/V2 playground setup and access controls are documented in `STEP_9F_PLAYGROUND.md` at the repository root.

This optional research tab is separate from the production RAG, agent, MCP and ticket flow. It does not call Groq. It is disabled by default and requires the authenticated user to have access to all indexed elements of SAN-MAN-001 revision 1.1 with the exact source hash used during training. No DB schema changes or reindexing are required.

## 1. Export on Kaggle

Keep the original notebook session and download its original results archive first. Paste the entire `kaggle_export_ollama.py` into a new cell after successful evaluation. Run it in that same notebook session. The cell checks the actual trained adapter and manifest, reloads the pinned base from the local cache at FP16 on CPU, merges the adapter, then converts the merged model to Q8_0 GGUF using the pinned llama.cpp converter. It does not train again or merge into the existing NF4 model.

Internet access (for llama.cpp), cached base model files, available CPU RAM (roughly 8–12 GiB), and temporary disk space are needed. A missing converter dependency should be resolved separately rather than reinstalling the working training stack. The export/conversion must be validated on Kaggle; it has not been executed here. Download `san_qlora_demo_*.zip` from the resulting link or Kaggle's Output / Files panel. Expect a multi-gigabyte archive. Preserve `san_qlora_results_*.zip` as the original experiment record.

## 2. Import locally

From the MantiClone repository root in PowerShell, extract the patch and your own downloaded Kaggle deployment archive. The archive is large: use Python's ZIP extractor instead of PowerShell Expand-Archive for it. Ensure enough disk space for the ZIP, unpacked GGUF, and Ollama's imported blob.

```powershell
$env:PYTHONPATH="src;."
$zip = Get-ChildItem "$env:USERPROFILE\Downloads\san_qlora_demo_*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
uv run python -m zipfile -e "$($zip.FullName)" experiments/san_qlora/artifacts
uv run python experiments/san_qlora/import_ollama.py
```

Only extract the archive you generated yourself. Ollama must be installed and running. The import checks the exact GGUF SHA-256 and uses the digest in the model name. It verifies the imported FROM blob digest. If this check fails, do not assume a different local model is your fine-tuned model.

## 3. Demonstrate

```powershell
$env:MAINTIDOC_SAN_QLORA_DEMO="1"
uv run streamlit run app.py
```

Log in with an account permitted to access the full SAN manual. Open **Fine-tuning SAN** and ask `Que contrôle précisément le LUN masking ?`. Compare the archived training metrics and new inference; try the same question with the retrieval checkbox off. The original notebook uses NF4 plus LoRA, while local inference uses merged Q8_0, so the outputs and scores may differ. Retrieved excerpts are not claim-verified citations. This is a research demo, not a maintenance decision tool.

Stop Streamlit and remove `Env:MAINTIDOC_SAN_QLORA_DEMO` to return to the ordinary interface. No production backend is replaced.

## Validation

15 offline tests pass; the original 17 evaluation questions also reproduce 17/17 excerpt retrieval hits. The new app code compiles. Streamlit integration, actual model merge, converter execution, Ollama import and real generation still require validation with your local artifacts. No GPU training or live model call was performed in the sandbox. The hashes verify artifact consistency, not independent proof of factual accuracy or provenance. Do not commit the downloaded model files to Git; the artifacts directory is ignored.
