# Step 8A-5: Z.ai provider

This patch adds a separate, explicitly selected `zai` backend. It does not modify the original `src/MantiClone` package, prompts, datasets, prior benchmark runners, or existing provider modules. It does not migrate or reindex the database.

## Setup

Extract the patch at the repository root and retain the existing `.env`:

```powershell
$env:PYTHONPATH="src;."
uv run pytest -q
```

The validated pre-patch local baseline was 1,193 passed and 1 skipped. This patch adds 43 offline tests and one Streamlit AppTest: expected local total 1,237 passed, 1 skipped. The actual Streamlit and live API tests require the user's environment.

The existing `ZAI_API_KEY` is sufficient. Never paste the actual API key into logs or chat. Optional settings (defaults):

```dotenv
ZAI_THINKING=enabled
MAINTIDOC_ZAI_VISION=0
```

The model pair is deliberately fixed: `glm-4.7-flash` synthesis and `glm-4.5-flash` claim review. Optional explicit cloud vision uses `glm-4.6v-flash`. No paid model, external tools, or automatic provider fallback is selected. The native HTTPS endpoint is `https://api.z.ai/api/paas/v4/chat/completions`; no new SDK or dependency is required. JSON mode is requested for the two text models, with the existing schema and strict local validation; optional vision uses the prompt and strict observation validation. Reasoning is enabled only for synthesis. Vision observations never establish equipment identity or authorization.

## Test sequence

```powershell
uv run python scripts/smoke_zai.py
uv run python scripts/trace_question.py "What is the power inlet connector type?" --backend zai --no-mcp --judge
```

Expected documentary answer: C14, Brocade G620 PDF page 79. First confirm both synthetic probes and then the full trace before starting the benchmark. The Streamlit selector adds `zai`; previous providers and the default Ollama selection are preserved.

### Complex-only comparison

```powershell
uv run python eval/run_zai_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8a5_zai_complex
uv run python eval/run_zai_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8a5_zai_complex --resume
```

The exact frozen cases B21-B30 and the existing scorer are reused. Existing 3,500 estimated prompt / 2,000 completion / 6,000 request token budgets are retained. Provider differences, including model pair and reasoning settings, are recorded in the new manifest. A passing automatic check is not proof of semantic accuracy. Keep previous benchmark results and review them separately.

Optional synthetic vision probe (only after the text probes work):

```powershell
uv run python scripts/smoke_zai.py --vision
```

Explicit `--allow-cloud-images` is required for the full visual benchmark profile and the CLI trace image path. To enable cloud image analysis in the Streamlit backend, set `MAINTIDOC_ZAI_VISION=1` intentionally. Only the prepared uploaded image is sent for the cloud observation step; ordinary text synthesis does not transmit images. Restrict external API tests to public manuals and synthetic data, never confidential material. Local OCR and CLIP remain available. Actual vision serialization and pricing must be confirmed live.

## Local quota controller

Z.ai account limits have not been supplied and are not inferred. The following caps are provisional project-defined rolling limits, shared across all three Z.ai models: 8 RPM, 120 requests/24h, 24,000 estimated tokens/minute and 240,000 estimated tokens/24h. The single persistent ledger `eval/results/.zai_quota.json` is shared by smoke, trace, UI, and the benchmark; requests outside these entry points are not tracked. Successful text usage reconciles the reservation where usage is available; failed/image calls retain conservative reserves. No automatic retries after HTTP or transport failures. The benchmark saves completed rows and stops on provider failure, leaving the interrupted case unscored in `quota_stops.jsonl`. Resume with the exact same settings and output directory; do not delete the ledger to bypass caps.

Official API documentation:
- https://docs.z.ai/guides/overview/pricing
- https://docs.z.ai/api-reference/llm/chat-completion
- https://docs.z.ai/guides/llm/glm-4.7
- https://docs.z.ai/guides/llm/glm-4.6v
- https://docs.z.ai/api-reference/api-code

The pricing documentation lists the selected model IDs as free; service availability, rate limits, and pricing may change. The adapter refuses model IDs outside the three-model allowlist. No paid billing should be enabled.

## Validation

Sandbox: 190 targeted existing regression cases passed before and after, 43 new offline cases passed, 6 existing dependency-related skips in both runs; seven intentional mutations detected. 91 existing source, prompt, provider and evaluation files were compared byte-for-byte and preserved. Streamlit AppTest, real database/graph wiring, live API compatibility, model quality, and latency remain pending local validation. No external API calls or live database changes were made during sandbox testing.
