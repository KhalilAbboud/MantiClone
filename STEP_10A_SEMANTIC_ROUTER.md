# Step 10A - semantic routing and intent classification

## Scope

Additive implementation of Agent 1, using the existing Cloudflare Workers AI
OpenAI-compatible backend (`@cf/openai/gpt-oss-20b`), and a standalone synthetic
probe. No changes to production Streamlit, Telegram, LangGraph, retrieval,
permissions, ticket generation, database schema, model files, dependency lock,
or existing benchmark results. The router is not automatically active yet.

The trusted application identity and ACL-visible PostgreSQL manual catalog
restrict candidates. The existing deterministic hard stop and explicit model,
manual, equipment and legacy alarm-reference conflicts have precedence. On an
ambiguous auto-routed text request, the classifier sees the question, static
catalog descriptions and up to eight ACL-scoped full-text hit counts (not raw
passages). It selects a permitted scope or requests clarification/abstains.
The existing dense/hybrid RAG search will remain in Agent 2; no embedding model
is downloaded or run by this probe. Model suggestions are not evidence and are
not proof that an asset, alarm, or diagnosis is correct.

Intent values: lookup, incident, ticket_request, comparison, other, unclear.
The decision also contains validated document IDs, up to six short suggested
retrieval terms, a fixed reason code, latency and available reported token
usage. `ticket_candidate` is an advisory hint for a routed single-document
incident/ticket request, not permission to create a ticket or a substitute for
existing ACL, cited-answer, asset binding and exact human approval checks.
The router does not generate an answer or invoke MCP. No implicit multi-manual
search, auto-retry, unrelated-primary fallback, or provider fallback.

One request maximum through the existing Cloudflare shared neuron ledger;
completion cap at most 1024 tokens, prompt cap at most 2400, request budget at
most 4096, subject to stricter existing environment budgets. The existing
transport's timeout and no-retry policy remain in effect. The router does not
wait on a minute-level quota limit; a blocked request is reported as failed,
not as a low-confidence route. Provider/DB details are not exposed to the probe.
The shared ledger must not be concurrently owned by another process.

## Install and run (PowerShell, repo root)

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\step_10a_semantic_router.zip" -DestinationPath . -Force
$env:PYTHONPATH="src;."
uv run pytest -q tests/test_step10a_semantic_router.py tests/test_cloudflare_backend.py
uv run python eval/check_semantic_router.py
uv run python eval/check_semantic_router.py --live --user tech-1
```

The last command prompts for the existing MaintiDoc password without displaying
it, verifies both manuals are ACL-visible, then sends only the built-in synthetic
questions to Cloudflare. It requires the existing PostgreSQL service and valid
Cloudflare credentials in `.env`. There are 13 synthetic probes; 11 can invoke
the classifier, and the critical-alarm and manual-conflict cases should stop
before invoking it. The probe prints fixed result categories, scope, intent,
latency and aggregate reported tokens. It does not send identity, group names,
DB titles, raw excerpts, images, passwords, or ticket data to Cloudflare. Do not
send confidential real-world questions when integrating this cloud router.
The default invocation without `--live` sends nothing. No API requests are
made by the tests. If quota/transport/DB is unavailable, the live suite stops
without scoring the blocked case. A bad JSON response, wrong classification or
wrong scope is a contract/quality failure, not a reason to loosen access guards.

## Validation

Sandbox: 62 offline contract tests passed against the current GitHub scope.py
(blob SHA f50c90451f09d841e051396d6fcc72dd263faccf, verified byte for byte).
Two additional local integration tests are included for the actual existing
safety and Cloudflare quota/backend modules. They were deselected in the
sandbox because the full repository/dependencies are unavailable here. The
CLI default (no API) was executed successfully. Real Cloudflare model behavior,
PostgreSQL and the integrated test suite require the user's local run. The 13
probes are a small hand-authored smoke test, not a statistical benchmark.

## Next: Step 10B

Wire the classifier into the existing LangGraph after authentication and
critical safety checks, with explicit opt-in and disclosure of cloud use.
Preserve deterministic photo routing and manual conflicts, bounded call counts,
SQL ACL and all citation/approval checks. Agent 2 uses the selected scope and
existing pgvector retrieval, then Groq synthesis; Agent 3 verifies the claims.
Only after real routing tests should its intent hint replace the old ticket
button heuristic, and never the security controls. Benchmark paired cases and
record actual router/synthesis/judge latency and costs in Step 10C.
