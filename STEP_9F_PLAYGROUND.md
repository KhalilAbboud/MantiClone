# Step 9F-A | Local fine-tuning playground

This patch updates the optional Streamlit research tab without changing the production
RAG graph, model backends, tickets, Telegram bot, database schema or MLflow importer.
It uses the exact V2 experiment whose model digest starts with `4f8e746163e3`.

## Install (PowerShell, repository root)

Stop Streamlit first. Extract the patch ZIP into the existing MantiClone root. Run:

```powershell
$env:PYTHONPATH="src;."
uv run python install_step9f_playground.py --dry-run
uv run python install_step9f_playground.py
uv run python -m pytest -q tests/test_step9f_playground.py tests/test_san_qlora_demo.py tests/test_step8b_mlflow_ui.py
```

The installer checks the existing code anchors and test expectations before changing
anything, preserves unrelated edits, and backs up the changed source/test/docs under
`data/step9f_playground_backup/`. It does not use Git. The existing tab-label tests
retain their assertions with the new `Fine-tuning` name.

## Launch

The new lab is deliberately local-only and opt-in. Choose an actual MaintiDoc login
with maintenance membership and full access to the exact SAN revision. Do not use a
Windows account name unless it is also a MaintiDoc login. To view available users and
groups (no password hashes):

```powershell
uv run python -c "from MantiClone.agent.login import UserStore; print(UserStore().list_users())"
$env:MAINTIDOC_FINETUNING_USERS = Read-Host "Authorized MaintiDoc login for local research"
$env:MAINTIDOC_SAN_QLORA_DEMO="1"
uv run streamlit run app.py --server.address 127.0.0.1
```

Allowlisting explicitly grants the selected operator access to the external research
corpus as well as the fine-tuned weights. Only allow users who may access those
materials, and verify their training/usage rights. The current user-store identity,
maintenance membership and full SAN ACL are rechecked on each rerun and before and
after a request. Brocade is available only if the full exact-hash indexed document
is accessible. Other V2 source documents are outside the production database and
are governed by this explicit operator allowlist. Do not expose Ollama or Streamlit
through a public tunnel or external interface. This is not a multi-tenant security
boundary against someone who already has OS access or direct access to Ollama.

V2 reads the existing directory `$env:USERPROFILE\Models\MaintiDoc\datacenter-v2`.
No GGUF, adapter or ZIP needs to be restored there; the imported model is verified
through Ollama `/api/show` before inference, and the small manifest, source manifest,
reviewed facts and evaluation summary must match the recorded experiment. If needed,
set `MAINTIDOC_FINETUNING_V2_DIR` to the actual extracted metadata directory. Keep
all those files, and retain the original results ZIP privately for reproducibility.
This patch intentionally supports the exact V2 experiment, not arbitrary future exports.

V1 still uses the existing `experiments/san_qlora/artifacts` directory and verified
V1 import contract. It requires its own adapter metadata/weights and imported model.
If V1 was removed to save disk space, V2 still works; restore the original V1 artifacts
and import only if you want the comparison. No model is downloaded automatically.

## Test in the UI

1. Log in as the allowlisted maintenance user and select **Fine-tuning**.
2. Choose **Datacenter V2**, scope SAN-LAB 2000, RAG on, thinking off,
   temperature 0, 192 output tokens, 2048 context, top K 3.
3. Ask `Que signifie AL01 et MaintiDoc peut-il modifier le zoning en production ?`.
   Offline retrieval on the real V2 facts returns L01, A06 and P07. Model generation
   is not guaranteed to be correct; inspect the retrieved excerpts (pages 5, 2, 6).
4. Disable RAG and submit the same question again. This is a deliberately unsafe
   *research comparison* of ungrounded text, not authorization to act. No tool or
   ticket action is available from the lab. Do not use outputs for maintenance.
5. Try NVIDIA Xid scope with `À quoi servent les erreurs Xid de NVIDIA ?`.
6. If both models are installed, select comparison mode. Both answer the same SAN
   question with the same retrieved evidence and settings, using their respective
   training prompts. They execute sequentially and release the model after each
   request to reduce memory pressure. Timings include model loading and should not
   be interpreted as steady-state inference benchmarks.

Controls are in a dedicated sidebar expander, visible whenever the optional tab is
enabled (Streamlit tabs render eagerly). Their widget state is isolated from the
production backend. No existing chat history is passed to the model. Thinking mode
is off by default; when enabled it can consume the whole output budget.

## Methodology

Local Ollama `/api/chat` receives the original system instructions, exact equipment
prefix for V2, scoped excerpts and an independent question. It is not byte-identical
to Hugging Face's tokenizer/template or NF4 inference. The conservative UTF-8 byte
budget may include fewer than K excerpts; this is displayed instead of silently
truncating the evidence. Only the 105 reviewed fact groups are used for live lexical
retrieval (deduplicated within a selected document); the larger raw V2 passage index
from the notebook is not used, because some PDF tables and columns were flattened
incorrectly. Explicit alarm identifiers AL-01/AL01 and Xid codes receive exact-match
priority. This is scoped BM25, not Step 10 semantic routing. Retrieved excerpts are
not claim-verified citations. The original NF4 notebook metrics and plots are shown
separately from live Q8 inference. V1/V2 archive metrics use different test sets.

## Verification and regression

41 new offline tests passed in the development sandbox. The actual V2 archive's four
metadata files were read and validated (105 groups, 8 documents, 16 metric rows).
The deployment record for that smoke test was reconstructed from the notebook's
export schema and the user's verified Ollama digest; the real deployment.json and
installed model remain to be validated on Windows. The compound AL01/zoning query
retrieved the correct alarm and prohibition passages at K=3. Mocked local requests
verify the request contract, errors and authorization behavior; no new inference
scores were generated. The sandbox has no Streamlit, PostgreSQL, Transformers or
Ollama and no network access to clone the repository. Full app integration, V1
artifacts and real Ollama inference must be tested locally. The integration installer
uses the exact source anchors inspected via GitHub and compiles the actual patched
local files before writing.

For the ordinary full regression, stop Streamlit and disable optional demo flags:

```powershell
$env:MAINTIDOC_SAN_QLORA_DEMO="0"
$env:MAINTIDOC_MLFLOW_UI="0"
$env:MAINTIDOC_GROQ_VISION="0"
uv run pytest -q
```

Step 9F-B (V2 archived metric import into MLflow) remains separate; do not point the
old SAN-only MLflow importer at V2 and expect it to accept the larger schema.
