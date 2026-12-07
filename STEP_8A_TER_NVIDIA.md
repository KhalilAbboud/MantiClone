# Step 8A-ter: NVIDIA hosted NIM prototype backend

This additive patch compares new models on the same MaintiDoc corpus and frozen 8A benchmark. It leaves Groq and Cloudflare unchanged, including their code fingerprints, quota files, checkpoints, dataset, prompts and index. No automatic fallback occurs. Only app.py, scripts/trace_question.py and the corresponding UI tests are extended. The NVIDIA modules live outside providers/ because the Cloudflare runner fingerprints that directory.

## Models and API contract

| Role | Hosted model ID | Starting configuration |
|---|---|---|
| Answer synthesis | `nvidia/nemotron-3-ultra-550b-a55b` | medium reasoning, at most 768 requested reasoning tokens and no more than half of the completion cap |
| Independent claim review | `nvidia/nemotron-3.5-lightning-30b-a3b` | reasoning enabled, at most 512 requested reasoning tokens and no more than one third of completion cap |
| Optional photo analysis | `nvidia/nemotron-3.5-super-vl-120b-a12b` | thinking disabled, one resized JPEG, completion cap 768 |

These are candidates, not established quality winners. NVIDIA's free Developer Program endpoints are for prototyping, research and development. Availability, limits and terms are account/model dependent; consult the current account. No paid endpoint or billing change is configured.

Official references checked December 7, 2026:
- https://docs.api.nvidia.com/nim/docs/product
- https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/build
- https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-ultra-550b-a55b-infer
- https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/build
- https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-5-lightning-30b-a3b-infer
- https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/build

The hosted Ultra catalog does not advertise constrained structured output. Requests use the same JSON-schema prompt and existing strict local Pydantic validation, not a server-side JSON constraint or tool calling. Only final content is passed to the validators, never reasoning content. The reported reasoning limits are requested parameters, not guarantees about server behavior. SDK retries are disabled. Text timeout is 30 seconds; vision timeout is 20 seconds. The existing graph's 60-second processing deadline remains in use (checked between graph operations, not a guaranteed hard wall-clock deadline). Text evidence defaults to the same 3500 estimated prompt tokens, 2000 completion cap, and 6000 request budget as the earlier provider comparisons. Token counts are estimates and tokenizer differences may affect actual usage. These runs compare complete model/provider configurations, not exclusively provider speed.

## Setup (PowerShell)

Extract the patch at the root of your existing repo. Keep all existing .env values and benchmark results. No new dependencies, reindexing or DB migrations.

```powershell
$env:PYTHONPATH="src;."
uv run pytest -q
```

Expected local regression baseline: 1114 passed, 1 skipped (1074 + 39 NVIDIA contract cases + 1 UI case), assuming the same dependencies and fixtures.

Sign in to https://build.nvidia.com/, open the model Build page, generate an NVIDIA API key for the hosted free prototype endpoint. Confirm the endpoint is free/available to your account before use. Add to the existing .env; never include your actual key in a screenshot, patch or trace:

```dotenv
NVIDIA_API_KEY=your_api_key
NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_JUDGE_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
NVIDIA_ULTRA_REASONING=medium
MAINTIDOC_NVIDIA_VISION=0
```

NVIDIA is explicit opt-in: choose the nvidia backend. Selected manual excerpts and questions are transmitted to NVIDIA when using it. Do not send confidential or personal material to the hosted prototype; the service may record inputs/outputs. Do not enable cloud image analysis until its synthetic probe works and you have permission to transmit the photos. Normal text calls strip attached images. The existing scoped retrieval, claim checks, injection guards, ticket approval rules and observation sanitization are unchanged.

## Validate first

```powershell
uv run python scripts/smoke_nvidia.py
uv run python scripts/trace_question.py "What is the power inlet connector type?" --backend nvidia --no-mcp --judge
```

The smoke script uses a synthetic JSON answer only, no PDF or ticket content. Both configured text models should pass, then the RAG trace should answer C14 and cite BROCADEG620/p79-tab1-r2. If a probe fails, send its sanitized status and do not run the full benchmark yet. Provider errors including HTTP 402/429 or timeout interrupt the batch; do not switch models secretly or delete the ledger to bypass a cap.

Optional vision smoke (sends a generated synthetic test image):

```powershell
uv run python scripts/smoke_nvidia.py --vision
```

It verifies the observation schema; examine readable/visible_text for actual recognition. Use --allow-cloud-images explicitly with a trace or full benchmark. For interactive uploads, only enable MAINTIDOC_NVIDIA_VISION=1 after this and after consenting to image transfer. Local OCR/CLIP remains available independently of cloud vision.

## Benchmark

```powershell
uv run python eval/run_nvidia_benchmark.py --suite text --profile text --limit 5 --out eval/results/8ater_nvidia_text
uv run python eval/run_nvidia_benchmark.py --suite text --profile text --limit 5 --out eval/results/8ater_nvidia_text --resume
```

The same 40 questions, source references and automatic scorer are used. For a small matched subset or a different model/effort/budget, start a distinct output directory; never resume against a different configuration. The existing Groq and Cloudflare benchmark commands and results are untouched. `--suite judge` can independently test Lightning against the same ten fixed drafts using its own output directory. Other suite/profile switches follow the existing 8A runner. The full profile requires `--allow-cloud-images`.

## Quota behavior

All NVIDIA calls in the app, trace, smoke and benchmark use the separate persistent ledger `eval/results/.nvidia_quota.json`. Conservative local caps across all NVIDIA models: 10 requests/minute, 150 requests/rolling 24 hours, estimated 30,000 tokens/minute and 300,000/rolling 24 hours. These are project limits, not published NVIDIA account quotas, a billing guarantee, or a mechanism for bypassing provider limits. Requests reserve estimated input + output cap before dispatch; known successful text usage is reconciled with 10% margin. Failed calls, missing usage and images retain their conservative estimates. Other external uses of the API key are not tracked. Provider/benchmark stops are recorded outside scored rows so interrupted cases remain pending; successful cases are not rerun. There is no hidden retry or model/provider switch.

## Validation and limitations

Sandbox: 76 existing Cloudflare/8A/quota tests passed, 4 dependency-related skips. With this patch: 114 passed, 5 skipped (38 additional runnable cases, one SDK-dependent skip). Tests use fake transports, real Pydantic image/JSON validation, real ledger/checkpoint logic, and dependency doubles for the graph composition. Seven targeted mutants detected: endpoint, reasoning cap, prompt schema/image separation, vision model mapping, shared quota, checkpoint stop, and provider-specific vision opt-in. All 69 files included in the reconstructed frozen provider/benchmark source set were unchanged; pyproject.toml and uv.lock are not included or edited. Real SDK serialization and new Streamlit AppTest require local dependencies; live endpoints, latency, model quality and image billing have not been verified. No claim of improved answer accuracy is made. Existing production code defaults to the original providers; the full corpus and all baseline results are preserved. Docker packaging is deferred to Step 8C.
