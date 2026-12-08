# Step 8B - Local MLflow experiment tracking

## Scope

Additive offline import of **actual** existing `eval/results/*/{run.json,summary.json,rows.jsonl}` benchmark checkpoints and the SAN notebook's **original** `san_qlora_results_*.zip` (or its extracted directory). The merged GGUF and Ollama are not required. The importer neither calls an LLM nor connects to pgvector/MCP. No production Python, prompts, pyproject, lock file, original benchmark or quota ledger changed. Original run files stay untouched. The benchmark runner fingerprints source and lock files; this patch adds no files under those paths.

MLflow 3.5.1 is pinned in the launch commands, in an independent uv-managed Python 3.12 environment. This avoids changing the project's Python 3.14 dependency set. Initial MLflow installation requires Internet. The dashboard uses a separate SQLite tracking DB and local artifacts. It is not the maintenance pgvector DB. Do not expose the unauthenticated local dashboard to the network.

## Windows / PowerShell (repo root)

1. Extract the patch and run the targeted tests:

```powershell
Expand-Archive -Force "$env:USERPROFILE\Downloads\step_8b_mlflow.zip" .
uv run pytest -q tests/test_step8b_mlflow_import.py
uv run python eval/import_mlflow.py --dry-run
```

2. Import actual benchmarks. The first command installs the isolated MLflow dependency and its dependencies into uv's cache; it does not update `uv.lock`.

```powershell
uv run --no-project --python 3.12 --with mlflow==3.5.1 --with sqlalchemy==2.0.44 python eval/import_mlflow.py
```

3. Optional but recommended: also import QLoRA. Select the *results* ZIP (not the adapter-only ZIP, demo patch or multi-GB GGUF). If multiple results archives exist, select the specific run you intend to present.

```powershell
$zip = Get-ChildItem "$env:USERPROFILE\Downloads\san_qlora_results_*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($zip) {
    uv run --no-project --python 3.12 --with mlflow==3.5.1 --with sqlalchemy==2.0.44 python eval/import_mlflow.py --qlora "$($zip.FullName)"
} else {
    Write-Host "SAN results ZIP not found in Downloads; skip QLoRA for now."
}
```

An identical snapshot is imported once. A resumed benchmark whose results changed produces a new snapshot, preserving history; compare only matched selections/settings, not every run indiscriminately. `--dry-run` uses stdlib only. An invalid snapshot is rejected and causes a nonzero exit; valid snapshots still import. Run the importer in one process after a benchmark has stopped or finished, not concurrently with a live benchmark writer. Direct artifact paths are local; the tracking directory is excluded from Git via its own `.gitignore`. Do not move the tracking DB or artifact directory without preserving their original absolute artifact locations.

4. Open a dashboard (from repo root, leave this command running while viewing):

```powershell
uv run --no-project --python 3.12 --with mlflow==3.5.1 --with sqlalchemy==2.0.44 mlflow server --backend-store-uri sqlite:///eval/mlflow_tracking/tracking.db --default-artifact-root eval/mlflow_tracking/artifacts --no-serve-artifacts --host 127.0.0.1 --port 5000 --workers 1
```

Visit http://127.0.0.1:5000. Stop the server with Ctrl+C. The tracking DB and artifacts remain.

## What to demonstrate

- **MaintiDoc - Benchmark**: generation, MCP, guard, approval, judge suites; select matching cases before comparing providers/settings. For original vs improved Brocade complex answers, use `corpus.BROCADEG620.complex.pass_rate` and its `n` denominator; original 0/10 and final improved 3/10 were reported by the user, but the importer reads actual local files, not those numbers. Show `complete_run` and `recorded_fraction` to distinguish partial runs. Select `latency_p95_s`, `simple_latency_p95_s`, `wall_latency_p95_s`, `citation_structural_validity`, `usage.total_tokens`, per-model usage if recorded. Reasoning tokens are included in completion tokens, not counted again. The automatic pass is not semantic accuracy. Structural citation validity is not factual support.
- **MaintiDoc - Retrieval**: compare the baseline, wide, rerank, adaptive profiles using `retrieval.recall_at_5`, `retrieval.ndcg_at_5`, `retrieval.mrr_at_10`, retrieval timing, and automatic pass rate for the same dataset and selection.
- **MaintiDoc - SAN QLoRA Training**: optimizer steps, train/validation loss history, exact base model revision, adapter and data hashes, peak allocated GPU memory where present.
- **MaintiDoc - SAN QLoRA Evaluation**: four conditions on identical 17 questions, compare `all.token_f1`, `heldout_fact.token_f1`, `unseen_wording.token_f1`, `all.exact_match`, `all.median_latency_s`. Lexical metrics are not factual accuracy. This records the notebook NF4 evaluation, not the later GGUF Q8 export. Human evaluation remains pending. LoRA training and reranker fine-tuning are separate experiments.

## Data contract / security

Explicit field allowlists for numeric metrics and identifiers. No raw prompt, answer, excerpt, ticket content, review comment, credentials, `.env`, model weights, or full source artifact copies. The QLoRA archive is read directly; no arbitrary ZIP extraction. Adapter/fact hashes checked against its manifest, counts and paired test identities checked, reported lexical/latency aggregates checked against recorded scores. This validates consistency of the exported archive, not authenticity of its origin or factual correctness of predictions. The benchmark import checks case IDs, completion flags, pass counts against rows, then preserves other numeric summary metrics as recorded. Missing semantic metrics are absent, not replaced by zero. MLflow runs are archival snapshots, not live instrumentation, model registry deployment, or a claim of new inference. Run names come from benchmark directory names; keep those names non-sensitive. The direct local store is not multi-user access-controlled; keep the dashboard localhost-only and files private.

## Validation and limits

18 offline tests passed in sandbox Python 3.13 using synthetic schema-conforming fixtures and an MLflow client double. Real archived benchmark directories and the actual Kaggle ZIP remain on the user's PC. Sandbox DNS access to PyPI failed and MLflow is not installed, so real MLflow persistence and browser UI were not tested here. The importer checks parameter/metric and artifact readback on the actual user run; its completed-run deduplication is sequential, not a concurrency lock. Full project regression remains the user's validation. No Groq quota used. No rerun of benchmarks required.

## Optional Streamlit launcher (8B UI follow-up)

The user confirmed 26 snapshots imported with zero rejections using the SQLAlchemy 2.0.44 pin. The multi-worker Windows server produced WinError 10022; use one worker. The optional tab starts the same pinned server from the already installed uv cache (offline), not a new MLflow service implementation. No new package is added to the project environment.

```powershell
$env:MAINTIDOC_MLFLOW_UI="1"
uv run streamlit run app.py --server.address 127.0.0.1
```

Log in with an existing maintenance-group account. Open **MLflow**, click **Lancer MLflow** if stopped, then **Ouvrir le tableau de bord MLflow**. If still starting, use **Actualiser l’état MLflow**. If a matching MLflow version already responds on localhost:5000, the tab reuses it without launching a second process; verify that the experiments are those of MaintiDoc. If another service is listening, stop it yourself or use the manual command after resolving the conflict. No arbitrary ports, commands, URLs, or paths are supplied by the browser. The version probe is not authentication or proof of the selected database.

The server opens a separate console on Windows; Ctrl+C there stops it. Closing Streamlit does not necessarily stop MLflow. The launcher excludes application secrets from the child environment and uses no shell. If the offline cache is absent, run the manual pinned server command once with internet access. Never use this flag on a shared, forwarded, proxied or remote deployment: the dashboard itself has no MaintiDoc ACL, even when the Streamlit tab is gated. It is intentionally not embedded in an iframe; do not disable MLflow's frame protections. The standard two tabs (and optional SAN tab) remain unchanged when this option is unset. MLflow snapshots are still refreshed through the importer after finished benchmarks, not automatically on chat requests.

Launcher validation: 21 new offline tests, plus the original 18 importer tests, passed in the sandbox. Three negative mutations (remote bind allowed, duplicate process launch allowed, application environment inherited) were detected. Actual Streamlit, MLflow, Windows process startup, the cached uv environment and browser link require the local smoke test; no real process was started in the sandbox.
