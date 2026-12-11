# Step 10C-A: paired Groq vs multiagent smoke benchmark

This is a small additive benchmark, not a production patch. It requires the installed Step 10B integration, both indexed original manuals, existing `eval/run_benchmark.py`, original benchmark source PDFs and hashes, the existing Groq/Cloudflare credentials and a maintenance login. No phone, bot startup, ticket write, retraining or new dependency is required. Stop Streamlit and Telegram and other benchmark processes before live execution. Use only the authorized synthetic demonstration corpus. The questions go to the selected providers as in the text production pipeline. The benchmark sets GPT-OSS-120B for both synthesis and review, v4/v3 prompts, low Groq reasoning, adaptive text retrieval, no image processing, no graph MCP. Agent 1 uses the existing GPT-OSS-20B Cloudflare router and shared neuron ledger. Both graph instances reuse a single local embedder; cold initialization is reported separately, not included in paired request time. The existing rolling Groq quota ledger is reused with default conservative benchmark limits; waiting is recorded and excluded from the processing clock. Do not delete quota ledgers or increase caps to bypass a quota stop. The benchmark performs authenticated read-only DB work. The existing Telegram TicketFlow.candidate is invoked with a synthetic request ID to measure eligibility; it does not arm a ticket, call Telegram or approve anything.

## Windows PowerShell (repository root)

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\step_10c_a_paired_benchmark.zip" -DestinationPath . -Force
$env:PYTHONPATH="src;."
uv run pytest -q tests/test_step10c_paired.py
uv run python eval/paired_multiagent.py
```

The default command lists the ten synthetic questions with expected status and document scope; no model calls. Start with four paired cases (eight graph runs):

```powershell
uv run python eval/paired_multiagent.py --live --user tech-1 --case P01 --case P03 --case P04 --case P07 --out eval/results/10c_pilot
```

Use your existing password at the private prompt. An interrupted pilot can be resumed by repeating the exact command with `--resume`. The selected cases, code and index hashes, budgets, retrieval settings and group hash must match. Do not reuse an existing run directory for a different case selection. If the pilot is complete, the full ten-case suite is available with `uv run python eval/paired_multiagent.py --live --user tech-1 --out eval/results/10c_full` (20 graph runs). Provider/ledger failures halt without scoring the affected case. Rate-limit waits can be substantial; do not run concurrently with other provider clients. No new model is downloaded by the benchmark, but the existing embedding model must be available as usual. Default graph processing budget is 120 seconds; separate over-60-second counts indicate the older performance target. This is a cooperative deadline, not a hard cancellation of an in-flight request.

## Results

`run.json` records frozen settings and fingerprints, `rows.jsonl` contains numeric/structural outcome records, `summary.json` compares completed matched pairs only, and `review/Pxx_backend.json` contains answers, actual citations and their shown excerpts for local human assessment. Keep this directory private and git-ignored. Send only the summary and terminal output for the initial review; no need to send raw evidence. MLflow import is a separate follow-up; this patch does not change the existing tracking database or importer. The local review files are not MLflow artifacts. Automated pass means the expected behavior, document scope, citation structure, relevant semantic intent, guard/call budget and ticket eligibility checks passed. It does not establish factual correctness, claim support, or broad generalization. Baseline has no semantic intent label, so its intent denominator is zero (not a failure). Case-specific expected outcomes may be stricter than a safe abstention. The cases overlap the earlier smoke tests and are not an independent held-out evaluation. Report individual outcomes, not an accuracy claim from this small sample. No MCP history or photo results are evaluated. Since the first paired graph path can be warm/cold in different ways, backend order alternates across cases. Model calls are measured at the chat wrapper and router metadata boundaries, not all HTTP retries. Missing token usage is counted separately. An interrupted partial line in rows.jsonl may need local repair; do not silently discard a completed result. Run only one benchmark process at a time. The existing graph code and application are unmodified.

## Validation

21 stdlib/pytest offline tests passed in the sandbox, using synthetic response objects to test the scoring and checkpoint functions. The live run uses the real repository runtime and provider adapters; LangGraph, PostgreSQL, Ollama and MLflow are not installed or connected in this sandbox. No live provider requests or local machine changes were made here. Check actual integration and quality with the pilot before running the full suite.
