# Step 8A-quater-b: Gemma 4 + Flash Lite

An explicit `gemma` backend using the same Google API key and native REST `generateContent` endpoint that passed the user's HTTP connectivity tests. The previously installed `gemini` backend still uses Hydrogen and 3.8 Flash. There is no automatic switching or fallback. Existing Groq, Cloudflare, NVIDIA and Gemini benchmark files, prompts, source package, data and quota ledgers remain unchanged. No new dependencies, migrations or reindexing.

## Install and validate

```powershell
$env:PYTHONPATH="src;."
uv run pytest -q
uv run python scripts/smoke_gemma.py
```

The expected regression baseline is 1193 passed, 1 skipped (1157 previous + 35 new offline cases + 1 Streamlit AppTest case). The smoke test sends one synthetic structured request per model, with no manual or ticket data. Stop if it fails. HTTP 200 on a plain text probe is not proof of the JSON contract.

Keep the existing `GEMINI_API_KEY` in `.env`. Keep all original Gemini model values. The new backend has fixed model roles independent of `GEMINI_MODEL` and `GEMINI_JUDGE_MODEL`. It defaults to `GEMMA_REASONING=high`; the optional alternate value `minimal` is a distinct experiment and must use a new output directory. Do not change settings while resuming. Free-tier inputs may be used for product improvement; use only public manuals and synthetic data. No implicit upload of image bytes; OCR and CLIP remain local. No provider tools, paid tier settings, automatic retries or billing changes.

## Direct complex benchmark

After both smoke probes pass:

```powershell
uv run python eval/run_gemma_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8aquaterb_gemma_complex
uv run python eval/run_gemma_benchmark.py --suite text --profile text --complex-only --limit 5 --out eval/results/8aquaterb_gemma_complex --resume
```

The frozen B21-B30 subset is identical to the earlier Hydrogen selection and Groq's complex-question subset (0/10 automatic passes). No simple cases required. Use the same resume command if a case is interrupted by provider failure; completed cases are preserved and interruptions are logged outside scored rows. Never delete quota ledgers to circumvent a limit. Human review is still required.

Optional UI/diagnostic: select `gemma` in Streamlit, or run `uv run python scripts/trace_question.py "What is the power inlet connector type?" --backend gemma --no-mcp --judge`. Cloud vision is intentionally not supported by this backend; the older Gemini backend remains unchanged. `--profile full` and explicit cloud-image requests are refused.

## Transport, budgets and quota

- Synthesis: `gemma-4-26b-a4b-it`, thinkingLevel `high`, schema in the existing system prompt, strictly validated locally. JSON MIME enforcement is deliberately not assumed for Gemma's free API.
- Judge: `gemini-3.5-flash-lite`, thinkingLevel `low`, JSON MIME plus existing schema in system prompt and local strict validator.
- Same estimated 3500 prompt / 2000 completion / 6000 total request token budgets as before. Reasoning consumes the completion budget and can cause truncation on complex cases. No claim that settings are identical across model families. Default sampling remains provider-defined. Native usage metadata is converted to completion including thought tokens (not counted twice). No raw thoughts returned as answers. No redirect of credential-bearing requests, fixed Google URL, 30s socket timeout, existing graph processing deadline (not a hard wall deadline).
- Dashboard-based rolling safety caps: Gemma 24 RPM, 12,800 combined estimated TPM, 12,000 RPD; Flash Lite 12 RPM, 200,000 combined estimated TPM, 400 RPD. Internal daily token bounds are implementation guards, not provider quotas. The new `.gemma_quota.json` ledger covers only the two new model IDs, shared across smoke, UI, trace and benchmark. Their buckets do not overlap the old `.gemini_quota.json` ledger. Reservation is persisted before dispatch; successful usage reconciles; failed/uncertain requests retain their reserve. External uses of the same key are not observed. Google's actual quota and availability remain authoritative.

References checked December 7, 2026:
- https://gemma.ai/deployment/gemini-api/ (model IDs, system instructions, high/minimal thinking, native REST)
- https://aistudio.google.com/docs/models/gemini-3.5-flash-lite (structured outputs, thinking, free-tier data use)

## Validation

Same sandbox conditions before/after: 155 existing benchmark/provider tests passed, 6 dependency-related skips; after patch 190 passed, 6 skipped (35 new runnable tests). Seven targeted mutations were detected (wrong endpoint, MIME routing, thinking setting, thought filtering, model quota bucket, HTTP stop, complex-case selection). All 88 reconstructed pre-existing files under the source, prompt, provider and eval directories were unchanged. Existing checkpoint fingerprint inputs are untouched. Native request serialization uses a fake opener, no network. The new Streamlit AppTest case, complete real graph/DB runtime and live structured responses require local validation; this patch does not establish answer quality or provider availability. No API calls were made in the sandbox. Docker packaging remains deferred to deployment step.
