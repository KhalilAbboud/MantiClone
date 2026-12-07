# Step 8A-bis: Cloudflare Workers AI (experimental provider)

This patch intentionally leaves `src/MantiClone/`, `prompts/`, `eval/run_benchmark.py`, `pyproject.toml` and `uv.lock` unchanged. Existing Groq checkpoints retain their code fingerprints, and the Groq quota ledger is untouched. The provider extension lives in `providers/`; the UI and diagnostic CLI can explicitly select it. The original graph, retrieval, citation checking, security gates and ticket approval are reused. No automatic provider switching is performed. The new benchmark runner uses the same dataset, source resolution, scoring and review helpers, with separate checkpoints.

## Credentials (do not share them)

1. Sign in to https://dash.cloudflare.com/ and select a Workers Free account (do not upgrade to Workers Paid for this experiment).
2. Open Workers AI > Use REST API > Create a Workers AI API Token. Use the prefilled scoped Workers AI token, for your account only, with Workers AI Read/Edit. Copy the Account ID (32 hexadecimal characters) and API token.
3. Add these settings to the existing `.env`. Keep all Groq settings unchanged. Do not commit or upload this file.

```dotenv
CLOUDFLARE_ACCOUNT_ID=your_account_id
CLOUDFLARE_API_TOKEN=your_api_token
CLOUDFLARE_MODEL=@cf/openai/gpt-oss-120b
CLOUDFLARE_JUDGE_MODEL=@cf/qwen/qwen3.8-27b
CLOUDFLARE_QWEN_REASONING=low
MAINTIDOC_CLOUDFLARE_VISION=0
```

The supported model IDs are `@cf/openai/gpt-oss-120b`, `@cf/openai/gpt-oss-20b`, and `@cf/qwen/qwen3.8-27b`. The endpoint is fixed to Cloudflare's OpenAI-compatible Workers AI REST API. Defaults retain the 3500/2000/6000 context/completion/request budgets; optional separate settings: `CLOUDFLARE_PROMPT_TOKENS`, `CLOUDFLARE_MAX_TOKENS`, `CLOUDFLARE_REQUEST_TOKENS`. The Cloudflare GPT-OSS request uses the documented `max_tokens` and the provider's default reasoning; Qwen uses `max_completion_tokens` and configurable low/medium/high reasoning. These are not identical to Groq's serving/reasoning settings. JSON mode is requested and existing local schema checks still apply. The model-specific API behavior needs the real endpoint smoke test. No manual figures are forwarded for synthesis.

## First run (PowerShell, repo root)

```powershell
$env:PYTHONPATH="src"
uv run pytest -q
uv run python scripts/smoke_cloudflare.py
```

The smoke sends only a tiny synthetic JSON question to each configured model, no manuals, tickets, or user data. Optional `--vision` sends only a synthetic test image. Do not send confidential documents or photos to a third-party endpoint without permission. Only if smoke passes, try:

```powershell
uv run python scripts/trace_question.py "What is the power inlet connector type?" --backend cloudflare --no-mcp --judge
```

Expected answer C14, manual BROCADEG620 page 79; not guaranteed. Then open Streamlit normally and explicitly select `cloudflare`. Existing `ollama` and `groq` choices and default ordering are unchanged. The UI's Cloudflare vision path is disabled until `MAINTIDOC_CLOUDFLARE_VISION=1` is configured. CLI vision requires `--allow-cloud-images`, even if the UI env setting is on. Cloudflare vision uses the same strict observation parser and untrusted-data handling as Groq, with Qwen's Cloudflare model ID. Schema validation failures still permit the graph's local fallback; provider/transport quota errors stop the Cloudflare run to avoid repeated requests. Docker deployment packaging will be updated in 8C if needed (existing images may omit `providers/`).

## Independent benchmark

```powershell
uv run python eval/run_cloudflare_benchmark.py --suite text --profile text --limit 5 --out eval/results/8abis_cloudflare_text
```

After initial validation, resume with the same flags plus `--resume` (the `--limit` may change). Other suites and profiles match `eval/run_benchmark.py`. For full visual, explicit `--allow-cloud-images` is required; `--profile local` uses local OCR/CLIP but still sends text evidence to Cloudflare for synthesis/judging. Example fixed-draft judge comparison: `--suite judge --judge-model @cf/openai/gpt-oss-20b --out eval/results/8abis_cloudflare_judge_20b` or `--judge-model @cf/qwen/qwen3.8-27b --out eval/results/8abis_cloudflare_judge_qwen`. Always use new output directories. Never resume a Groq run using the Cloudflare runner. Human review export/score flags are unchanged. Cloudflare model choice, quota settings, actual image hashes and code/index fingerprints are recorded. The Groq runner still resumes exactly as before.

## Free quota and limitations

Workers AI documentation lists **10,000 neurons per day**, shared across models, resetting at 00:00 UTC. This patch uses an independent conservative *rolling* 24-hour 8,000-neuron budget, 2,500 neurons/minute, 20 requests/minute, 500 requests/24 hours. This is a local estimate, not an account billing API or guarantee. The same `.cloudflare_quota.json` ledger is used by smoke, trace, UI and benchmark calls. Stop other Cloudflare processes before running a benchmark (exclusive lock); do not delete the ledger to bypass limits. API usage outside this patch is not tracked. Stay on the free plan and monitor Workers AI usage in the dashboard. Paid accounts may incur charges outside the free allowance. Quota reservations use uncached token prices, reconcile successful text calls from reported usage with a 10% cushion, and retain estimates for uncertain or vision calls. Cloudflare's actual image accounting has not been validated; the image estimate is deliberately provisional. Any provider error stops the batch and leaves the interrupted case pending. For 429 this may reflect daily allocation or capacity, not necessarily a per-minute limit. No implicit retries or Groq fallback.

Official references (checked 2026-12-07):
- https://developers.cloudflare.com/workers-ai/get-started/rest-api/
- https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/
- https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/
- https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/
- https://developers.cloudflare.com/workers-ai/platform/pricing/
- https://developers.cloudflare.com/workers-ai/platform/errors/

## Validation scope

Offline tests use fake API transports, actual JSON validation, fake time and temporary quota ledgers; graph wiring uses dependency doubles. The original 8A benchmark regression tests run unchanged. Live API behavior, actual neuron billing, real PostgreSQL/Streamlit integration and answer quality are pending local validation. No live requests or credentials were used in the sandbox. Do not compare incomplete or differently configured runs as if they were a controlled same-model serving benchmark.
