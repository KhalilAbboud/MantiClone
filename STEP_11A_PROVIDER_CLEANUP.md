# Step 11A - Provider cleanup

## Scope

Retire NVIDIA NIM, Gemini, Gemma / Flash Lite, Z.ai and OpenRouter from the application, Telegram bot and diagnostic CLI. Keep Ollama, Groq, Cloudflare and the opt-in multiagent profile (Cloudflare router + Groq specialist and verifier).

The installer modifies seven existing source/test files using checked anchors, removes the five dedicated provider packages and their obsolete benchmark, smoke and test scripts, and optionally removes known retired provider assignments from `.env` and `.env.example`. Old Telegram keyboard labels are explicitly rejected rather than passed to an LLM as questions. Unsupported backend names fail closed. Retired-provider source files and the originals of modified files are stored in `data/step11a_backup.zip`, not permanently discarded.

Preserved: historical evaluation data, quota histories, MLflow experiments, manuals, PostgreSQL data, Ollama models, fine-tuning artifacts, and shared Python dependencies (including GPU-related dependencies that may still be used by local models). No benchmark or model requests are made. The diagnostic CLI retains its existing Ollama/Groq/Cloudflare modes; the multiagent profile remains available in Streamlit and Telegram.

The completed Step 10C-A pilot is retained. Formal 10C-B evaluation and its MLflow comparison are deferred by the user. Telegram live verification remains deferred until the phone is available.

## Windows PowerShell installation

Stop Streamlit and Telegram. From the repository root, extract the patch, then:

```powershell
$env:PYTHONPATH="src;."
uv run python install_step11a.py --dry-run --clean-env
uv run python install_step11a.py --clean-env
```

Run the actual installation only if the dry-run succeeds. `--clean-env` is optional; use it to remove unused credentials and settings from this repository's dotenv files. It does not modify Windows environment variables or revoke any external API keys. It also preserves unrelated variables, including `NVIDIA_VISIBLE_DEVICES`.

If dotenv contains an old default Telegram backend, change it to a retained backend before installation. If the existing Telegram allowlist includes retired entries, the installer removes those entries but does not add new ones. A retired-only allowlist is rejected. For example, a supported configuration is:

```dotenv
MAINTIDOC_TELEGRAM_BACKENDS=ollama,groq,cloudflare,multiagent
MAINTIDOC_TELEGRAM_BACKEND=multiagent
MAINTIDOC_MULTIAGENT=1
```

**Keep the backup private.** When `--clean-env` is used, the local rollback archive may contain the original `.env` and its credentials. The installer checks that `data/` is excluded by `.gitignore`. Do not upload or share the backup. The installer will not overwrite an existing backup. Incompatible source layouts or residual imports of retired providers stop the preflight before any files are changed.

## Offline regression

```powershell
$env:MAINTIDOC_SAN_QLORA_DEMO="0"
$env:MAINTIDOC_MLFLOW_UI="0"
$env:MAINTIDOC_GROQ_VISION="0"
$env:MAINTIDOC_MULTIAGENT="0"
uv run pytest -q tests/test_step11a_cleanup.py tests/test_app.py tests/test_step9c_telegram_backends.py
```

These are offline unit tests, not inference benchmarks. Restart Streamlit with `MAINTIDOC_MULTIAGENT=1` for the multiagent option. Confirm that only the four intended entries are offered; no question needs to be sent.

```powershell
$env:MAINTIDOC_MULTIAGENT="1"
uv run streamlit run app.py --server.address 127.0.0.1
```

## Validation and limitations

- 12 installer tests passed on synthetic source/backup fixtures, covering dotenv handling, idempotence, preserved results, safe preflight failure, rollback and unsupported backend names.
- 45 Telegram backend tests passed against the reconstructed current bot and test source. The reconstructed pre-cleanup source blob hashes match the GitHub files inspected before this patch. These tests require no Telegram messages or provider requests.
- The installer checks all remaining Python imports before modifying files. Actual installation and the Streamlit AppTest suite require the local repository and environment. No full-project regression or live inference was run here.
- The historical benchmark scores remain unchanged. Removing retired-provider test files lowers the total number of collected tests; that is expected and not a claim that previously failing tests were repaired.
- Step 11B will focus on caching expensive embedding initialization and simplifying the retained runtime; those behavior changes are deliberately not included here.
