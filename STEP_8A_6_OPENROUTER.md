# Step 8A-6: OpenRouter free-only model gateway

This patch follows Step 8A-5 (local baseline 1237 passed, 1 skipped).
OpenRouter is an explicitly selected backend; Groq, Cloudflare, NVIDIA, Gemini,
Gemma and Z.ai retain their existing adapters and benchmark checkpoints.
The RAG graph, retrieval, scope checks, approval rules, claim validators,
benchmark dataset and scoring are unchanged. No new dependencies or reindex.

## Install and smoke-test

From the repository root in PowerShell:

```powershell
Expand-Archive -Force "$env:USERPROFILE\Downloads\step_8a_6_openrouter.zip" .
$env:PYTHONPATH="src;."
uv run pytest -q
uv run python scripts/smoke_openrouter.py
```

Expected local regression count: 1298 passed, 1 skipped (60 new offline tests,
one new Streamlit test). The test for the existing backend selector also
includes the newly supported option. Use your existing `OPENROUTER_API_KEY`
in `.env`. No other environment change is required. Do not share keys.
No secret or `.env` file is included in the ZIP.

Default synthesis: `baidu/ernie-5.5-flash-preview:free` (medium reasoning).
Default judge: `google/gemma-4-31b-it:free` (low reasoning).
Default vision: `nvidia/nemotron-3.5-super-vl:free` (low reasoning), off by default.
The initial pair tests model families not yet evaluated together. Their
availability, actual reasoning controls, adherence to JSON, latency and answer
quality must be verified live. The adapter requests JSON using the existing
schema in the prompt; it does not assume server-enforced JSON schema support.
Strict local schema/claim/citation validation remains authoritative.

The curated model allowlist, verified against the free catalog on 2026-12-07:

| Model ID | Text synthesis or judge | Explicit image analysis |
|---|---|---|
| `baidu/ernie-5.5-flash-preview:free` | yes | no |
| `google/gemma-4-31b-it:free` | yes | yes |
| `google/gemma-4-26b-a4b-it:free` | yes | yes |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | yes | no |
| `nvidia/nemotron-3.5-lightning:free` | yes | no |
| `nvidia/nemotron-3.5-super-vl:free` | yes | yes |

Optional environment settings (defaults shown):

```dotenv
OPENROUTER_MODEL=baidu/ernie-5.5-flash-preview:free
OPENROUTER_JUDGE_MODEL=google/gemma-4-31b-it:free
OPENROUTER_VISION_MODEL=nvidia/nemotron-3.5-super-vl:free
OPENROUTER_REASONING=medium
OPENROUTER_JUDGE_REASONING=low
MAINTIDOC_OPENROUTER_VISION=0
```

Allowed text reasoning settings: `none`, `low`, `medium`, `high`. If the same
model is used for synthesis and judge, set the same reasoning effort for both.
Model-specific support is determined by OpenRouter and the upstream endpoint;
an unsupported setting can stop the run. Model choices are explicit and not
randomized. New free models outside this curated list require a reviewed code
change. A free variant can disappear or become unavailable.

## Live RAG check and complex benchmark

```powershell
uv run python scripts/trace_question.py "What is the power inlet connector type?" --backend openrouter --no-mcp --judge
uv run python eval/run_openrouter_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8a6_openrouter_complex
uv run python eval/run_openrouter_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8a6_openrouter_complex --resume
```

First confirm both smoke tests and the simple RAG question (C14, Brocade
p79). The complex benchmark selects exactly B21-B30. The fixed evidence
budget is 3500 estimated prompt tokens and 2000 completion tokens, with a
6000 estimated request limit, matching the existing provider comparisons.
The text transport timeout is 40 s per call; vision is 20 s. The existing
60-second graph processing budget remains in place, though synchronous
network calls can exceed that graph budget before returning.

The local quota ledger is `eval/results/.openrouter_quota.json`, shared across
all OpenRouter models and the UI, smoke, trace, benchmark commands. It reserves
one request before dispatch (including failures). It caps at 16 requests per
rolling minute and 40 per rolling 24 hours, below the published free-tier
20 RPM / 50 RPD. The underlying generic ledger's `tokens` field is one request
unit, not a token count for this provider. Actual token counts and estimates
are separately recorded. Usage outside this adapter is not tracked.
Provider-level availability, account limits, and billing remain authoritative.
On 429, 503, timeout, invalid provider envelope, unexpected model or reported
nonzero cost, the runner stops and leaves the interrupted case pending; the
previous completed cases remain on disk. Failed attempts are recorded in
`quota_stops.jsonl`, not as scored results. Keep the ledger and checkpoints.

Different model configurations use different output directories. Do not change
model or reasoning settings and resume the old run. Benchmark configuration
fingerprints include the selected models, reasoning, zero-price policy and
source files. The response's validated model revision and short upstream
provider name are recorded when available. Upstream hosting may vary between
requests; this is not a controlled comparison of identical model weights and
hosting infrastructure.

For example, if the default synthesis model is unavailable, test a different
explicit free model with a temporary override:

```powershell
$env:OPENROUTER_MODEL="nvidia/nemotron-3-ultra-550b-a55b:free"
uv run python scripts/smoke_openrouter.py
Remove-Item Env:OPENROUTER_MODEL
```

Do not repeatedly retry unavailable providers. No automatic provider failover,
random model routing, paid model fallback, external provider tools or plugin
invocations are enabled. Requests require a curated `:free` model, a
zero-price ceiling for prompt, completion, request and images, and disabled
provider fallback. If a provider reports nonzero cost the run stops; this
cannot reverse a charge already applied by the service. For further billing
protection keep your account free and inspect OpenRouter Activity:
https://openrouter.ai/activity

Free API requests may be processed or retained by upstream providers. Use only
public manuals and synthetic test data. The explicit OpenRouter option in
Streamlit displays a warning. Uploaded images are processed locally by default;
raw cloud images require `MAINTIDOC_OPENROUTER_VISION=1` in the UI or explicit
`--allow-cloud-images` in the trace or full benchmark profile. The strict
observation parser and local safety checks are retained.

## Validation in sandbox

- 233 existing benchmark/provider tests passed, 6 skipped, before and after.
- 60 new OpenRouter offline tests passed, covering native request serialization,
  model/price/fallback restrictions, strict parsing, image opt-in and the
  shared request quota, provider error handling and checkpoint recovery.
- Eight targeted mutations detected by the new tests.
- 95 existing source, prompt, benchmark and provider files checked unchanged.
- Streamlit unavailable in sandbox, so the updated/new UI tests need local
  execution. No real OpenRouter API requests were made in sandbox.

References checked 2026-12-07:
- https://openrouter.ai/collections/free-models
- https://openrouter.ai/pricing
- https://openrouter.ai/docs/guides/routing/provider-selection
- https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
- https://openrouter.ai/baidu/ernie-5.5-flash-preview:free
- https://openrouter.ai/google/gemma-4-31b-it:free
- https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free
