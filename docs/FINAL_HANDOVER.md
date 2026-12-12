# MaintiDoc (MantiClone) - Local release handover

## Purpose

MaintiDoc is an authenticated, evidence-grounded assistant for data-center maintenance. It retrieves indexed manual content, produces structured answers with document/page/element citations, and supports technician-reviewed maintenance tickets. It does not operate equipment or execute the procedures it describes.

## Architecture

```mermaid
flowchart TD
    U[Streamlit or Telegram] --> A[Authenticated identity and ACL]
    A --> S[Deterministic safety and scope gates]
    S -->|Critical signal| E[Escalate]
    S -->|Ambiguous scope| C[Clarify]
    S -->|Multi-agent text; original corpus| R[Cloudflare GPT-OSS-20B semantic router]
    S -->|Other backend or explicit uploaded PDF| Q[Scoped retrieval]
    R --> Q
    Q --> P[PostgreSQL pgvector and local multilingual-e5-small embeddings]
    P --> G[Selected synthesis backend]
    G --> V[Structural citation checks and configured semantic review]
    V -->|Bounded repair| Q
    V --> F[Answer with citations or abstention]
    F -->|Eligible original-manual incident| T[Human ticket review and explicit approval]
    T --> M[MCP maintenance ticket service]
    ADM[Administrator PDF upload] --> I[Local text extraction and transactional embedding index]
    I --> P
```

LangGraph coordinates the request pipeline. LangChain retrieval components prepare authorized evidence; pgvector and full-text search combine candidate rankings. The multi-agent profile uses a Cloudflare router and Groq synthesis/claim review, with the existing local safety checks taking precedence. The router's decision is advisory, not authorization or confirmed equipment identification. The same Groq model may perform synthesis and review as separate calls; the review is not independent ground truth. Other retained backends are Ollama, Groq and Cloudflare. Their review and vision behavior depends on configuration.

The original corpus is Brocade G620 and SAN-MAN-001 (fictional SAN-LAB 2000). The administrator library permits additional text PDFs. These have digest-derived identifiers and maintenance ACLs; use the explicit Chat selector with Ollama, Groq or Cloudflare. Multi-agent mode forces automatic selection of the original corpus and disables the PDF selector. They do not expand the automatic equipment router, support image-based diagnosis, or authorize ticket creation. The CPU embedding model initializes lazily on first actual use and is reused within each Python process.

## Supported local deployment

Use the existing Windows/uv project and PostgreSQL/pgvector service. Run the app on the laptop; use Docker for the database if that is how the project is already installed. Do not recreate the database volume or run a full index rebuild just to launch the application. The full containerized app has not been validated for the final provider and playground layout.

Prerequisites: the project's Python 3.14 environment and lockfile, running PostgreSQL with its existing schema, the original indexed PDFs and local figure assets, and the relevant provider credentials or a running Ollama instance. Tesseract is needed for the original OCR/photo features. MLflow and fine-tuning playground are optional. Keep any existing `.env` private. If environment synchronization is needed, use `uv sync` (may download dependencies); no new dependency is introduced by Step 11D.

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH="src;."
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_SAN_QLORA_DEMO="1"
$env:MAINTIDOC_FINETUNING_USERS="tech-1,admin"
$env:MAINTIDOC_MLFLOW_UI="1"
$env:MAINTIDOC_GROQ_VISION="0"
$env:GROQ_MODEL="openai/gpt-oss-120b"
$env:GROQ_JUDGE_MODEL="openai/gpt-oss-120b"
uv run streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Sign in as an existing account. MLflow is a loopback-only optional dashboard; its local tracking store is `eval/mlflow_tracking`. Use the MLflow tab to launch it when needed. Do not expose it on a public interface. The playground is restricted to its configured users; a visible tab is not itself authorization.

The admin account uses both `admin` and `maintenance` groups. To create it only if it does not already exist:

```powershell
uv run python scripts/manage_users.py add admin --groups maintenance admin
uv run python scripts/manage_users.py list
```

Passwords are prompted privately. No default administrator password is supplied. An admin has the extra Documents tab and the technician's maintenance privileges. The PDF ingestion service rechecks the current account before management operations. Visitors must not receive maintenance-only evidence.

### Add a manual

In Documents, expand `+ Ajouter un PDF`, choose a trusted native-text PDF, confirm authorization, and click `Indexer le PDF`. Limits: 25 MiB, 300 pages, 1.5 million extracted characters, 2,000 chunks. Empty-text pages are skipped; scanned PDFs require external OCR before upload. Original bytes are saved in `data/raw/uploads`, keyed by SHA-256. Embeddings are committed with the index records. Identical content is recognized; existing manuals are not replaced. Select the new PDF explicitly in Chat with a standalone backend (Ollama, Groq or Cloudflare). Uploading is local and does not invoke a cloud LLM; later cloud-backed answering may send the question and retrieved excerpts. Do not upload confidential or unauthorized documents. Uploaded PDFs use text retrieval only, not the original figure or table extraction workflow.

### Telegram (live check deferred)

Once the phone is available, in a separate terminal with the configured private-chat mappings and token:

```powershell
$env:PYTHONPATH="src;."
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_TELEGRAM_BACKENDS="ollama,groq,cloudflare,multiagent"
$env:MAINTIDOC_TELEGRAM_BACKEND="multiagent"
$env:MAINTIDOC_TELEGRAM_TICKETS="1"
$env:MAINTIDOC_GROQ_VISION="0"
uv run python telegram_bot.py
```

Select Automatique, then test an original SAN incident, a documentary lookup and an ambiguous LED report. Only a complete, eligible, cited incident answer should offer a ticket. Preparation must never create it; review the asset and exact content, then approve explicitly only if a real write is intended. The bot's manual keyboard still covers the two original manuals, not the uploaded PDF library. Use Streamlit for the latter.

## Offline release validation

Stop the app and bot. From the repository root:

```powershell
$env:PYTHONPATH="src;."
$env:MAINTIDOC_SAN_QLORA_DEMO="0"
$env:MAINTIDOC_MLFLOW_UI="0"
$env:MAINTIDOC_GROQ_VISION="0"
$env:MAINTIDOC_MULTIAGENT="0"
uv run python scripts/check_release.py --db
uv run pytest -q tests
```

The preflight reads local configuration and, with `--db`, uses a read-only PostgreSQL transaction to check maintenance-visible elements and their embeddings. It does not print credential values, make model requests or modify the database. Check all FAIL diagnostics before continuing. Credential-presence checks do not prove that a provider key works. A missing optional MLflow store or TEST_DATABASE_URL is reported as skipped, not silently claimed successful. Database-dependent tests must use a distinct database whose name ends in `_test`; never set TEST_DATABASE_URL to the development database. The existing fixtures skip database-dependent tests if the dedicated test database is unavailable. Do not run additional live benchmarks for release acceptance.

Record the actual full pytest result and investigate any failure rather than deleting tests or relaxing assertions. The final test count differs from earlier counts because retired-provider tests were archived and new tests were added. The previous confirmed 1,859 passed / 1 skipped result is historical, not the final release count.

## Evidence and results to retain

- Step 10A: 119 targeted tests passed; previously ambiguous R08 was corrected and passed the live targeted probe. The earlier full router probe was 12/13; do not present a fresh full 13/13 run as measured.
- Step 10B: 228 targeted tests passed; four live Streamlit smoke paths demonstrated SAN routing/answer, Brocade answer, clarification and critical escalation. Telegram multi-agent live verification remains deferred.
- Step 10C-A: four paired pilot questions, both architectures 3/4 behavioral/structural passes. Multiagent scope 3/3 versus Groq 2/3. Median processing 6.46 s versus 4.05 s, with quota waits excluded. P03 remains a recorded failure, not repaired by this release. Small sample, not a factual-accuracy evaluation or proof of superiority. Additional formal benchmarks and their MLflow comparison intentionally skipped to save time/quota. Preserve the original results.
- Step 11A: 86 local targeted tests passed after archiving five retired providers.
- Steps 11B/C: the administrator upload and indexing flow was confirmed working locally by the operator. Final runtime latency was not re-benchmarked. The new offline unit/graph tests are in the repository.
- Fine-tuning V2 is experimental, not the production answer backend. Historical QLoRA/RAG metrics and archive snapshots remain separate from live evaluation. In particular, overlap/F1 scores are not factual accuracy. MLflow preserves the existing experiment history.

## Final acceptance checklist

- [ ] Read-only preflight reports no failures and complete original/uploaded text indexes.
- [x] Full offline pytest run recorded; the Windows backup-test assertion was corrected and retested.
- [ ] Administrator sees the Documents tab and can index an authorized PDF; already confirmed by the operator.
- [ ] Technician sees the uploaded manual in the Chat selector without the Documents tab; visitor cannot access restricted content.
- [ ] Five tabs coexist for admin when the optional modules are enabled; MLflow remains local.
- [ ] Telegram multi-agent and ticket button smoke check completed later, without unnecessary ticket writes.

## Preservation, recovery and known limits

Keep local backups, the PostgreSQL database/volume, `data/` (manuals, users, uploads, processed figures, audit logs), MLflow tracking data, model artifacts and historical evaluation results. The Step 11A rollback ZIP can include the old `.env`; keep it private and never commit/share it. Do not delete `data/` or run `docker compose down -v` as a cleanup step. Save backups separately before any index rebuild or migration. The patch installers are for the versions described in their stage docs; do not rerun old installers over newer code just to start the application.

This release is an academic local prototype, not a production maintenance controller. Document authorization, local PDF trust, model verification limitations, untested general-purpose automatic routing, quota limits and pending Telegram integration verification must be stated in demonstrations and reports. Do not expose the local app or credentials to untrusted users.


### Final regression record

Local full regression: 1,929 passed, one failed, one skipped (13 dependency warnings). The sole failure compared archived CRLF bytes with an LF string; the backup test now compares original bytes. The corrected release-tool file passed all 16 tests. No fresh full-suite run was performed after that correction. The multi-agent layout tests separately passed 11/11. The Telegram multi-agent live check remains deferred.

Historical root step notes and retired installer originals are preserved locally in `data/release_history.zip`. Test-only copies of the installers still referenced by regression tests live under `tests/_installer_fixtures/`; they are not deployment scripts. Pytest discovery defaults to `tests/`.
