# Step 9F-B - Datacenter V2 in MLflow

Additive archival import of the completed Datacenter V2 results ZIP. No changes to app.py, the playground, existing SAN V1 imports, providers, dependencies, or production database. The existing Step 8B snapshot writer supplies the local SQLite tracking store, artifact storage, read-back checks and sequential deduplication. No live inference, model download, training, or cloud API calls.

## Run from the repository root (PowerShell)

Stop any concurrent MLflow imports/benchmark writers. Stop the MLflow server if it is running to avoid SQLite writer contention. Extract this patch into the repo root.

```powershell
$env:PYTHONPATH="src;."
uv run python -m pytest -q tests/test_step9f_mlflow_v2.py tests/test_step8b_mlflow_import.py
$zip = "$env:USERPROFILE\Downloads\datacenter_qlora_v2_results_20261211_143658_892101.zip"
Test-Path $zip
uv run python eval/import_datacenter_mlflow.py --results "$zip" --dry-run
uv run --no-project --python 3.12 --with mlflow==3.5.1 --with sqlalchemy==2.0.44 python eval/import_datacenter_mlflow.py --results "$zip"
```

If the results ZIP is stored elsewhere, adjust `$zip` to its full path. Use the original **results** archive, not the adapter-only archive or the extracted Ollama deployment folder. The results archive includes trainer_log.json and adapter weights required for provenance validation. The merged GGUF file is not needed. Initial isolated dependency setup may need internet if the uv cache was cleaned; no project lockfile change is required.

Expected: 5 validated snapshots, then 5 processed snapshots, with each run marked imported or already imported. Repeating the import sequentially with the same archive should not duplicate completed snapshots. Existing V1 runs remain unchanged. No script modifies or extracts the original archive.

Launch the existing Streamlit/MLflow tabs:

```powershell
$env:MAINTIDOC_FINETUNING_USERS="tech-1"
$env:MAINTIDOC_SAN_QLORA_DEMO="1"
$env:MAINTIDOC_MLFLOW_UI="1"
$env:MAINTIDOC_GROQ_VISION="0"
uv run streamlit run app.py --server.address 127.0.0.1
```

Log in with the authorized maintenance account, launch/open MLflow from its tab, and inspect:

- **MaintiDoc - Datacenter V2 QLoRA Training**: 1 run with optimizer steps, trainable fraction, duration, memory, loss histories, and best epoch. `eval_loss` contains the three epoch evaluations; `restored_eval_loss` is the final evaluation after restoring the best checkpoint (epoch 1). This separation avoids a misleading final improvement at epoch 3. The raw training log is retained only in the original archive.
- **MaintiDoc - Datacenter V2 QLoRA Evaluation**: 4 matched runs (base_closed, base_rag, qlora_closed, qlora_rag). Compare `all.token_f1`, `all.median_latency_s`, `all.median_generated_tokens`, `all.exact_match`, `all.retrieval_hit_at_3` (RAG only), and `heldout_document.token_f1`. The QLoRA runs also include paired F1 gain and improved question counts versus their respective base condition.

## Verified archived metrics (actual completed results ZIP)

| Condition | Mean lexical F1 | Median latency (s) | Questions |
|---|---:|---:|---:|
| base_closed | 0.143860 | 16.841895 | 27 |
| base_rag | 0.230802 | 15.419687 | 27 |
| qlora_closed | 0.293038 | 4.295853 | 27 |
| qlora_rag | 0.463904 | 4.363953 | 27 |

168 optimizer steps; 222 train rows, 12 validation rows, 27 test questions; 108 evaluated responses. The 8 source documents include Brocade as the independent held-out test manual. Training duration 578.5024 s. Epoch validation losses 1.261618, 1.393701, 1.719209; restored best checkpoint validation loss 1.261618. Retrieval hit@3 16/27 on the matched RAG conditions. Lower latency partly reflects shorter outputs; it is not an inference-engine benchmark.

## Validation and limitations

25 offline tests passed using synthetic schema fixtures and a writer double; actual original V2 results ZIP passed a separate dry-run. The importer verifies archive member uniqueness, adapter/source/fact file hashes, source and dataset counts, disjoint held-out document/validation splits, intentional unseen-wording overlap, no exact train/test question overlap, paired cases and retrieval flags, and recomputes every lexical EM/F1 score plus aggregate metrics from stored predictions. Source PDF and reviewed CSV hashes are provenance values, not a new check of those external files. Archive internal consistency is not independent authentication. Human review remains pending; lexical overlap is not factual correctness. The archived test covers SAN and held-out Brocade only, not the new training domains. Notebook NF4 scores are not scores for the local merged Q8 Ollama model or current fact-group playground. V1/V2 test sets, prompts and retrieval indexes differ; do not compare as if they were identical. Only allowlisted numeric metrics, fixed identifiers, digest strings and sanitized score/corpus/history artifacts are stored. Raw answers, source passages, model weights, and credentials stay out of MLflow. MLflow itself is not installed in the sandbox; local database persistence/browser and full project regression remain to be verified on your machine. Keep the unauthenticated MLflow dashboard localhost-only.
