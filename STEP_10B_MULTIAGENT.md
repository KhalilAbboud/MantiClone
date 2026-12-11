# Step 10B: opt-in multi-agent orchestration

Prerequisite: Step 10A clarification fix (`providers/semantic_router.py`, version `10a-v2`). Keep the existing PostgreSQL/pgvector index, Cloudflare credentials, Groq credentials, manual ACLs, and current user accounts. No new Python dependencies, model downloads, or database migrations.

## Install (Windows PowerShell, repository root)

Stop Streamlit and Telegram before changing files. Extract the ZIP into the repository root. The installer checks exact anchors in the existing sources and parses every transformed Python file before making changes; it refuses if any anchor is missing or duplicated. It backs up modified files under `data/step10b_backup/`. It preserves unrelated local changes, including the fine-tuning playground. `--dry-run` never modifies existing source files. Do not bypass a failed preflight.

```powershell
$env:PYTHONPATH="src;."
uv run python install_step10b.py --dry-run
uv run python install_step10b.py
uv run pytest -q tests/test_step10b_policy.py tests/test_step10b_graph.py tests/test_step10a_semantic_router.py tests/test_step10a_clarification.py tests/test_step9c_telegram_backends.py tests/test_step9d_telegram_tickets.py
```

The sandbox ran 41 policy tests successfully with the actual Step 10A Decision and document scope implementations. The installer transformation/idempotence was also checked on the archived Telegram/ticket sources and backend test file. The production LangGraph, PostgreSQL, live providers and Streamlit were not executable here; the real graph integration tests and application smoke tests must pass locally. No live provider request was made to develop this patch.

## Streamlit

```powershell
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_GROQ_VISION="0"
$env:GROQ_MODEL="openai/gpt-oss-120b"
$env:GROQ_JUDGE_MODEL="openai/gpt-oss-120b"
uv run streamlit run app.py --server.address 127.0.0.1
```

Choose `multiagent` in the backend selector, then `Automatique (routage sémantique)` in the manual selector. The two Groq model settings above select the agreed GPT-OSS-120B synthesis and verification model; the runtime respects configured Groq models. This backend requires answer_v4 and claim-review v3, regardless of legacy prompt-selector settings; judge=False is rejected. Agent 1 is the existing Cloudflare GPT-OSS-20B classifier. Enable the profile only for authorized demonstration data. Cloudflare receives the question, fixed authorized catalog descriptions and bounded local full-text hit counts; Groq receives the question and the authorized evidence selected by the existing pipeline. The text classifier never receives photos, user identity, tickets, or documentary excerpts. Photo and preexisting observation requests use the established Groq image pipeline, with no extra Cloudflare call. If Groq vision is explicitly enabled, the existing Groq image upload policy still applies.

Test these independent requests:

1. `Je vois orange et alarme AL-01 affichée sur le contrôleur A, que dois-je vérifier ?` Expect SAN scope and incident intent, cited answer or a safe abstention if evidence/verification is insufficient.
2. `Que signifie AL-01 ?` Expect SAN lookup; no semantic ticket candidate.
3. `Le chemin fibre de HBA1 de la maquette pédagogique est dégradé, on fait quoi ?` Expect SAN incident even without alarm code.
4. `Je vois un voyant orange. Que faire ?` Expect clarification, not guessed equipment and no synthesis.
5. `Que signifie AL-03 ?` Existing escalation gate before Cloudflare or Groq.
6. `How many SFP+ and QSFP ports does the G620 have?` Expect Brocade scope, verified citations or safe abstention.

Inspect the displayed Agent 1 status/intent/document scope/latency and the graph trace. On a simple fully answered request, the intended path includes authz, gate, semantic_route, retrieve, optional MCP enrichment, synthesize, verify, respond. The router is included in llm_calls. Existing retry nodes can add calls. The Cloudflare shared neuron ledger is used; existing Groq handling is unchanged (not a new Groq quota ledger).

## Telegram

In the separate terminal that runs the bot:

```powershell
$env:PYTHONPATH="src;."
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_TELEGRAM_BACKENDS="ollama,groq,cloudflare,multiagent"
$env:MAINTIDOC_TELEGRAM_BACKEND="multiagent"
$env:MAINTIDOC_TELEGRAM_TICKETS="1"
$env:MAINTIDOC_GROQ_VISION="0"
$env:GROQ_MODEL="openai/gpt-oss-120b"
$env:GROQ_JUDGE_MODEL="openai/gpt-oss-120b"
uv run python telegram_bot.py
```

Existing Telegram token and authenticated user mapping must be configured. The multi-agent runner is available only when the flag is set and all three provider credential settings are present. If you do not want it as default, leave `MAINTIDOC_TELEGRAM_BACKEND=groq` and select `Multi-agent (CF + Groq)` from `/backend`. The user's chosen manual remains authoritative and explicit conflicting scopes require clarification. The semantic classifier's output only controls the ticket affordance for text requests; a full cited answer from one manual, maintenance group, verified asset binding and exact human approval are still required. A lookup cannot become a semantic ticket suggestion. Explicit opt-out remains guarded by the existing ticket-declined rule. Ticket drafting and title formatting remain the existing deterministic logic, not a new LLM write path. The existing photo/legacy ticket behavior is unchanged.

## Security, retrieval and rollback

Agent 1 is a real optional node in the existing LangGraph graph, not a second independent chat app. Hard-stop and deterministic manual conflict logic precede it. The Step 10A ACL-visible candidate catalog and existing LED clarification guard remain intact. Model output is checked again at the graph boundary; denied, ambiguous, out-of-scope or invalid results never widen retrieval or trigger synthesis. Any router failure stops the request, without a hidden provider/manual fallback. A valid single-document route may add one bounded local retrieval hint query when the existing planner has only one query; the original question is retained, all queries use the same scope and SQL ACL, and existing multi-facet/multi-manual plans are preserved. Search hints are untrusted and never inserted as instructions. Router timing, intent, status, IDs and input/output counts are included as audit metadata; no raw search terms or provider payloads are written by the new metadata helper. An attempted classifier call counts against the existing graph call budget, including failures. A deadline check occurs before and after classification; provider timeout remains independently bounded by the Step 10A Cloudflare adapter.

This is an opt-in integration, not a claim of improved end-to-end accuracy. Step 10C will measure routing and answer quality/latency against the baseline and archive results to MLflow. The existing production profiles remain selectable. Disable `MAINTIDOC_MULTIAGENT` (or set to `0`) and select a legacy backend to return to the old execution path. If reverting source files, stop the app and restore the corresponding original files from `data/step10b_backup/` (do not overwrite newer changes). Use your normal IDE review workflow.
