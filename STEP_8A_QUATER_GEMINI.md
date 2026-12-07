# Step 8A-quater: Gemini specialist backend

This additive patch makes Google Gemini an explicit backend for the existing LangChain/LangGraph RAG pipeline. Groq remains the existing primary choice for the project; the Streamlit default is unchanged (Ollama). No automatic model/provider switching. No edits to existing source package, prompts, data, benchmark runner or dependency lock. Gemini modules live in their own directory, outside the frozen Cloudflare and NVIDIA packages. Existing provider result directories, checkpoints and quota ledgers are not modified.

## Models and API

- Synthesis: `gemini-4-hydrogen`, medium thinking.
- Claim verification: `gemini-3.8-flash`, low thinking.
- Optional vision: `gemini-4-hydrogen`, low thinking. Disabled by default.
- Google Developer API through the existing OpenAI SDK, fixed base URL `https://generativelanguage.googleapis.com/v1beta/openai/`. No provider tools, web grounding, paid inference tiers, retries, or hidden fallback.
- JSON object response mode, original schema in prompt, original local validation. This does not promise server-enforced field-by-field schema adherence.
- Same text budgets as our previous comparisons: 3500 estimated prompt tokens, 2000 maximum completion tokens, 6000 request budget, 256 headroom. Thinking consumes completion capacity. Medium thinking may exhaust the output reserve on difficult questions; any larger-budget experiment requires a new result directory, not changes to this baseline. Gemini temperature is left at its provider default; these are comparisons of complete model/provider configurations, not identical decoding settings.
- SDK timeout 30 s for text, 20 s for vision; existing 60 s graph processing deadline remains (checked between operations, not a hard wall-clock deadline). Quota pacing is excluded from benchmark processing latency and tracked separately.

Official references checked December 7, 2026:
- https://ai.google.dev/gemini-api/docs/openai
- https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen
- https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash
- https://ai.google.dev/gemini-api/docs/rate-limits
- https://ai.google.dev/gemini-api/docs/pricing

## Install and smoke test

Extract the patch at the root of the validated repository. Keep all existing `.env` values and result files. No dependency additions, index updates or DB migrations.

```powershell
$env:PYTHONPATH="src;."
uv run pytest -q
```

Expected local regression baseline: 1157 passed, 1 skipped (1114 + 42 Gemini contract cases + 1 Streamlit case), assuming the same environment and fixtures.

Use the existing API key from the free AI Studio project. Verify the project has no paid billing attached. Add these settings to `.env` without replacing existing keys; never share the actual key in logs or screenshots:

```dotenv
GEMINI_API_KEY=your_existing_key
GEMINI_MODEL=gemini-4-hydrogen
GEMINI_JUDGE_MODEL=gemini-3.8-flash
GEMINI_HYDROGEN_REASONING=medium
MAINTIDOC_GEMINI_VISION=0
```

```powershell
uv run python scripts/smoke_gemini.py
```

Two synthetic requests, one per text model. This verifies the basic JSON contract without sending real manual/ticket data. If either fails, stop and diagnose before benchmarking. Selecting Gemini explicitly sends questions and authorized excerpts to Google. Free-tier data may be used for product improvement: use only public manuals and synthetic data, not private tickets, equipment records, personal data or confidential documents. Keep image analysis off until the separate synthetic vision probe (`--vision`) passes and you have authorization to transfer images. Existing access checks, observation sanitization and ticket approval rules remain in the graph.

## Direct complex-question comparison

```powershell
uv run python eval/run_gemini_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8aquater_gemini_complex
uv run python eval/run_gemini_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8aquater_gemini_complex --resume
```

The first run selects B21-B25; the second continues with pending cases up to B30. The frozen subset contains exactly ten complex Brocade cases, not a modified dataset. The baseline is Groq's 0/10 automatic passes on B21-B30. Do not compare this subset to another provider's full 40-case score. No need to run the simple questions first. Preserve results; human review is still required. A larger prompt/completion budget or a different model configuration must use a new output directory. `--complex-only` must be repeated on resume. Other suites and profiles use the existing benchmark flags; full visual profile requires explicit `--allow-cloud-images`.

Optional interface use: select `gemini` in the backend menu. Optional diagnostic: `uv run python scripts/trace_question.py "What is the power inlet connector type?" --backend gemini --no-mcp --judge`. This spends two or more requests, so skip it if prioritizing complex cases.

## Quotas

The provided dashboard shows 5 RPM, 250k input TPM and 20 RPD for each model. The project ledger uses conservative per-model caps of 4 RPM, 200k estimated combined tokens/minute and 18 requests per rolling 24 hours. The 3.6m internal token/24h ceiling is only an implementation guard, not a stated Google quota. Google's RPD reset is midnight Pacific time; our rolling window is intentionally more conservative. All Gemini calls from UI, smoke, trace and benchmark use `eval/results/.gemini_quota.json`. The Hydrogen bucket includes both synthesis and optional vision. Retries/repair calls count against their actual model. Reservations are persisted before API dispatch, usage reconciled on successful text responses, and uncertain calls remain charged conservatively. API and transport stops are written outside scored rows; resume keeps completed cases. Other uses of your project/API key are not observed. No guarantee that 10 complex scenarios fit in one day: smoke uses one request per model, and corrections/reviews can require additional requests. Do not delete the ledger or change the project to bypass limits.

## Validation and limitations

Sandbox: 114 existing benchmark/provider cases passed (5 dependency-related skips); with the new Gemini suite 155 passed, 6 skipped (41 new runnable cases, one SDK-dependent skip). Seven targeted mutations were detected (endpoint, JSON mode, vision thinking, per-model quota, minute cap, complex selection, checkpoint stop). All 77 reconstructed frozen source/prompt/provider/benchmark dataset files were unchanged by the patch. No pyproject or uv.lock edits. Tests use fake transports, real local schema validation and ledger/checkpoint logic, graph wiring doubles, and the frozen benchmark selector. Real SDK serialization, Streamlit AppTest and live Gemini behavior require the user's environment; no API calls were made in the sandbox. We have not established Gemini quality, actual token usage, latency, image billing or improved complex-question results. Automated routing and expanded evidence experiments are deferred until comparative results exist. Deployment packaging remains Step 8C.
