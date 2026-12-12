# MaintiDoc (MantiClone)

An academic, evidence-grounded maintenance assistant for data-center equipment. It answers questions from authorized PDF manuals, cites document/page/element references, verifies generated claims and supports human-reviewed maintenance tickets.

## Features

- Streamlit chat and a Telegram bot with authenticated users and access-controlled retrieval.
- PostgreSQL/pgvector, full-text search, cached multilingual embeddings and adaptive RAG.
- LangGraph orchestration; Ollama, Groq, Cloudflare and a multi-agent profile (Cloudflare routing, local retrieval, Groq answer and claim review).
- Safety gates, citation checks, bounded repair and explicit human approval for MCP ticket creation.
- Administrator-only PDF upload and local text indexing; imported PDFs are manually selectable with standalone backends.
- Optional local MLflow dashboard and QLoRA demonstration playground.

## Run on the laptop

Use the existing Python 3.14 / uv environment, running PostgreSQL/pgvector instance, indexed manuals and private `.env` configuration. From the project root in PowerShell:

```powershell
$env:PYTHONPATH="src;."
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_SAN_QLORA_DEMO="1"
$env:MAINTIDOC_FINETUNING_USERS="tech-1,admin"
$env:MAINTIDOC_MLFLOW_UI="1"
$env:MAINTIDOC_GROQ_VISION="0"
uv run streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` and sign in with an existing account. The admin account has the `admin` and `maintenance` groups. In multi-agent mode, the manual selector is disabled and automatic routing covers the two original manuals. Select imported text PDFs with one of the standalone backends instead.

## Documentation and validation

- [Final architecture, deployment and handover](docs/FINAL_HANDOVER.md)
- [Historical evaluation results](docs/RESULTS.md)

```powershell
$env:PYTHONPATH="src;."
$env:MAINTIDOC_SAN_QLORA_DEMO="0"
$env:MAINTIDOC_MLFLOW_UI="0"
$env:MAINTIDOC_GROQ_VISION="0"
$env:MAINTIDOC_MULTIAGENT="0"
uv run python scripts/check_release.py --db
uv run pytest -q tests
```

The recorded full local regression returned 1,929 passed, one failed (a Windows newline assertion in a backup test), and one skipped. The corrected release-tool test file subsequently returned 16 passed. This is not a new full-suite run. The final Telegram multi-agent live test is deferred. Model verification is not independent ground truth; this is a local academic prototype, not an equipment controller.

Keep credentials, user data, manuals and local backup archives private. Do not delete the database volume or the `data/` directory during housekeeping.
