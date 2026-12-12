# Steps 11B/C - Runtime optimization and administrator PDF library

## Installation

Stop Streamlit and Telegram. Extract the patch at the repository root.

```powershell
$env:PYTHONPATH="src;."
uv run python install_step11bc.py --dry-run
uv run python install_step11bc.py
```

The installer verifies unique source anchors and Python syntax before modifying existing files. It backs them up in `data/step11bc_backup.zip`. This patch does not run a benchmark, create an account, alter database tables, remove documents, change model settings, or contact inference providers.

Run targeted offline tests:

```powershell
$env:MAINTIDOC_SAN_QLORA_DEMO="0"
$env:MAINTIDOC_MLFLOW_UI="0"
$env:MAINTIDOC_GROQ_VISION="0"
$env:MAINTIDOC_MULTIAGENT="0"
uv run pytest -q tests/test_step11bc_admin.py tests/test_step11bc_graph.py tests/test_step6_ui_catalogs.py tests/test_app.py tests/test_step10b_graph.py
```

## Administrator account

Create the account using the existing password-prompting CLI. The `maintenance` group preserves technician access; the additional `admin` group grants PDF management. Existing accounts are not modified.

```powershell
uv run python scripts/manage_users.py add admin --groups maintenance admin
uv run python scripts/manage_users.py list
```

Choose a private password when prompted. If `admin` already exists, inspect its groups rather than replacing the account silently.

## Five-tab local application

```powershell
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_SAN_QLORA_DEMO="1"
$env:MAINTIDOC_FINETUNING_USERS="tech-1,admin"
$env:MAINTIDOC_MLFLOW_UI="1"
$env:MAINTIDOC_GROQ_VISION="0"
uv run streamlit run app.py --server.address 127.0.0.1
```

Sign in as `admin`. The Documents tab lists the original manuals and uploaded documents, with element, embedding and indexed-page counts. Expand `+ Ajouter un PDF`, select a trusted text PDF, confirm authorization to index it for the maintenance group, and click `Indexer le PDF`. After the transaction commits, the file is available in the Chat manual selector. Sign in as `tech-1` to confirm that the newly indexed manual is selectable but the Documents tab is absent. No cloud inference is needed for these checks.

## Design and limitations

- The CPU multilingual-e5-small model is initialized only on the first actual embedding request in each Python process and is reused under a lock. Graphs, DB connections, ACL decisions, and user sessions are not cached. The first retrieval still incurs initialization, and the local Streamlit and Telegram processes have separate caches. Other graph construction and DB overhead remain. No live speedup is claimed.
- A new PDF is stored under `data/raw/uploads/<sha256>.pdf`, not its user-supplied filename. Each uploaded document has a digest-derived ID, revision `1`, and maintenance ACLs. Existing originals, corpus IDs, vectors and tickets are not replaced. Reuploading identical bytes returns unchanged. The upload uses an advisory transaction lock and a single database transaction. A raw original may remain after failed indexing, but no incomplete document is published by the uploader.
- Limits: 25 MiB, 300 pages, 1.5 million extracted characters and 2,000 chunks. Only native PDF text is indexed. Empty-text pages are skipped and their count is reported. Scanned PDFs need OCR first; images, structured tables and figure matching are not indexed by this uploader. Only trusted, authorized PDFs should be uploaded.
- Uploaded references require explicit manual selection in Streamlit. The original two-document automatic router is unchanged. Explicitly selected uploads in multiagent use the existing Groq synthesis/verification path without the Cloudflare classifier. Legacy conflicting-equipment and critical-alarm gates still apply. New uploads do not support ticket proposals or history enrichment. Telegram's manual selector remains unchanged.
- All local ingestion uses the existing 384-dimensional embedding model, the existing pgvector schema, and parameterized SQL. No document contents are sent to cloud services during upload. When using cloud answer backends later, authorized retrieved excerpts may be transmitted as in the original app.
- Fine-tuning and MLflow remain optional local features, and the fine-tuning allowlist must explicitly include admin. The Documents tab checks current UserStore membership at entry and for writes, not the account name alone.
- Sandbox: 29 offline tests passed, including synthetic PDF extraction, permission checks, fake SQL transactions, and cache behavior. Local Streamlit, real PostgreSQL, and full graph regression are not verified here. No additional cloud benchmarks were run.
