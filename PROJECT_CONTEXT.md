# MantiClone — Project Context Summary

> Agentic multimodal RAG maintenance assistant for SAN storage equipment.
> Stack: LangGraph · pgvector (PostgreSQL) · Ollama / Groq · MCP (stdio) · Streamlit · Python 3.14 · uv

---

## Architecture Overview

```
PDF Manual
    └─► ingest/ ──► PostgreSQL (pgvector)
                        │
User question           │
    └─► agent/graph ────┤
         │  ├─ authz    │◄── retrieval/ (hybrid search + RRF + rerank)
         │  ├─ gate     │◄── mcp_server/ (open tickets, history)
         │  ├─ retrieve │
         │  ├─ enrich_mcp
         │  ├─ synthesize ◄── generation/ (Ollama / Groq)
         │  ├─ verify (judge)
         │  └─ respond
         │
         └─► Streamlit app / CLI
```

**Agent nodes (LangGraph):** `authz → gate → retrieve → enrich_mcp → synthesize → verify → respond`  
**Model calls per query:** 1–2 (synthesize + optional judge)  
**Typical latency:** ~2–5 s on Groq API · ~3–8 min on CPU (Ollama local)

---

## Source Tree (`src/MantiClone/`)

### `agent/` — LangGraph agent & runtime

| File | Purpose |
|------|---------|
| `graph.py` | LangGraph graph definition; all nodes (`authz`, `gate`, `retrieve`, `enrich_mcp`, `synthesize`, `verify`, `respond`); `run_agent()` entry point |
| `state.py` | `AgentState` TypedDict — `question`, `user`, `evidence`, `tickets`, `equipment_id`, `final`, … |
| `deps.py` | `Deps` dataclass — `retrieve`, `synthesize`, `analyze`, `judge`, `fetch_tickets` callables |
| `runtime.py` | Wires real deps (DB + Ollama/Groq); `build_agent()`, `make_client(backend=)`; supports `backend="ollama"` or `"groq"` |
| `groq_compat.py` | Thin shim: makes `openai.OpenAI` look like `ollama.Client` for `.chat()` calls |
| `app_support.py` | Streamlit-free helpers: `Job` (background thread), `run_request()`, `fetch_element()`, `approve_ticket()`, `draft_for()` |
| `cli.py` | CLI entry point (`uv run python -m MantiClone.agent.cli`); flags: `--equipment`, `--user`, `--yes/-y`, `--no-mcp` |
| `mcp_client.py` | `MCPMaintenanceClient` async+sync wrappers; `approve_and_create_ticket()`, `extract_ticket_proposal()`, `proposal_is_safe()` |
| `guard.py` | Injection filter: `filter_evidence()`, `filter_tickets()`, `filter_observations()` |
| `audit.py` | Metadata-only JSONL audit log; `scrub()` / secret redaction |
| `login.py` | PBKDF2-HMAC-SHA256 (600k iters), 5-strike lockout, atomic `users.json` |
| `photo_match.py` | Photo-to-figure visual similarity matching |
| `ticket_draft.py` | Builds structured `TicketDraft` from agent output |
| `timing.py` | `TimedClient` wrapper; `collect()` context manager for LLM call timing |

### `mcp_server/` — MCP stdio server (3 tools)

| File | Purpose |
|------|---------|
| `server.py` | MCP server entry point; exposes `get_equipment_history`, `get_open_tickets`, `create_ticket` |
| `tickets.py` | DB logic for all 3 tools + authorization check per call |
| `auth.py` | HMAC-SHA256 signed tokens: `mint_auth_token()`, `mint_approval_token()`, `verify()`, `content_hash()` |

### `ingest/` — PDF ingestion pipeline

| File | Purpose |
|------|---------|
| `extract.py` | PyMuPDF-based extractor; produces `Element` objects (text / table / figure) with page, section, ACL metadata |
| `load.py` | `load_pdf()` → upserts into `documents`, `elements`, `text_embeddings`; `default_embedder()` (sentence-transformers) |
| `describe.py` | VLM figure description via Ollama (Qwen3-VL); cached to `data/processed/descriptions/` |
| `ocr.py` | OCR fallback for image-only pages |
| `clip_index.py` | CLIP image encoder setup (unused in production — figures use VLM text descriptions) |
| `rebuild.py` | Reproducible full rebuild: drop → migrate → ingest → describe → verify counts |

### `retrieval/` — Search & ranking

| File | Purpose |
|------|---------|
| `search.py` | `dense_keys()` (pgvector cosine), `fulltext_keys()` (PostgreSQL FTS), `rrf()` (Reciprocal Rank Fusion) |
| `evidence.py` | `select_evidence()` — budget-aware evidence selection with modality caps (text / table / figure) |
| `rerank.py` | `rerank()` with CrossEncoder; `passage_texts()` DB fetch |
| `metrics.py` | `recall_at_k()`, `hit_at_k()`, `mrr_at_k()`, `ndcg_at_k()` |
| `finetune.py` | Reranker fine-tune experiment (synthetic data; concluded no gain — RRF kept as default) |
| `rerank_data.py` | Synthetic training data generation for reranker |
| `clip.py` | `text_encoder()` for CLIP-based retrieval (optional, off by default) |

### `generation/` — LLM generation layer

| File | Purpose |
|------|---------|
| `schema.py` | `AnswerOut` Pydantic model (`answer` first, `status` last — constrained decoding); `ProposedTicket` |
| `synthesize.py` | `make_synthesize_fn()` — builds messages, calls `client.chat()`, parses `AnswerOut` |
| `judge.py` | `make_judge_fn()` — evidence-grounding verification step |
| `vision.py` | `make_analyze_fn()` — VLM photo analysis node; `prepare_image()`, `clean_observations()` |
| `citations.py` | `check_citations()`, `trim_citations()` (max 4 citations enforced) |

### `evaluation/` — Evaluation utilities (src package)

| File | Purpose |
|------|---------|
| `scoring.py` | Answer scoring logic |
| `injection.py` | Injection attack test harness |
| `errors.py` | Error taxonomy helpers |

---

## Entry Points

| Command | What it runs |
|---------|-------------|
| `uv run python -m MantiClone.agent.cli "question"` | CLI agent |
| `uv run streamlit run app.py` | Streamlit web UI |
| `uv run python -m MantiClone.mcp_server.server` | MCP stdio server |
| `uv run python -m MantiClone.ingest.rebuild` | Full index rebuild |
| `uv run pytest` | 248 tests |

---

## Eval Scripts (`eval/`)

| File | Purpose |
|------|---------|
| `run_answer_eval.py` | Runs QA benchmark against all heldout sets |
| `run_retrieval_eval.py` | Retrieval metrics (recall, MRR, nDCG) |
| `run_judge_eval.py` | Judge-graded answer quality |
| `run_injection.py` | 8 injection attacks — all blocked |
| `error_analysis.py` | Error taxonomy: hallucination / citation_miss / wrong_status / content_error / false_negative |
| `rescore.py` | Re-score existing results against updated rubric |

**Benchmark results (prompt v3, `heldout2_set`, 10 questions):** 10/10 passed · 8/8 injections blocked

---

## Prompts (`prompts/`)

| File | Used by |
|------|---------|
| `answer_v3.yaml` | Main synthesis prompt (current default) |
| `evidence_check_v2.yaml` | Judge prompt (current default) |
| `visual_analysis_v1.yaml` | Photo analysis node |
| `figure_description_v1.yaml` | VLM figure description during ingest |

---

## Database (`db/init/`)

Applied in order at container startup:

| Migration | Contents |
|-----------|---------|
| `001_extensions.sql` | `pgvector`, `pg_trgm` extensions |
| `002_schema.sql` | `documents`, `elements`, `text_embeddings`, `image_embeddings` tables + HNSW indexes |
| `003_fts_includes_figure_description.sql` | FTS index update to include VLM-generated descriptions |
| `004_tickets.sql` | `tickets` table |
| `005_fts_includes_ocr.sql` | FTS index update to include OCR text |

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| VLM text descriptions for figures (not CLIP embeddings) | Qwen3-VL outperforms zero-shot CLIP on technical SAN schematics; `image_embeddings` table exists but is unpopulated |
| RRF over fine-tuned reranker | Fine-tune experiment on synthetic data showed no gain; RRF is simpler and faster |
| `AnswerOut` field order fixed (`answer` first, `status` last) | Constrained decoding relies on this order — do not reorder |
| MCP over HTTP | stdio transport; no network surface; auth tokens are HMAC-signed per-call |
| Groq backend via `groq_compat.py` shim | Minimal change — no refactor of call sites; switch via `GROQ_API_KEY` in `.env` + sidebar dropdown |

---

## Environment Variables

```
DATABASE_URL          postgresql://manticlone:<pw>@localhost:5432/manticlone
POSTGRES_PASSWORD     DB password
OLLAMA_HOST           http://127.0.0.1:11434 (default)
VLM_MODEL             qwen3-vl:4b-instruct (default)
MCP_SECRET            long random string for HMAC token signing
GROQ_API_KEY          (optional) enables Groq backend
GROQ_MODEL            openai/gpt-oss-120b (default when Groq enabled)
MAINTIDOC_CLIP        0/1 — enable CLIP retrieval (default off)
MAINTIDOC_IMAGES      0/1/2 — figures sent to answer model (default off)
ANSWER_PROMPT         v1/v2/v3 — prompt version override (default v3)
JUDGE_PROMPT          v1/v2 — judge prompt version (default v2)
```

---

## Tests (`tests/`) — 248 total

Grouped by area: `agent`, `app`, `audit`, `citations`, `cli`, `clip`, `describe`, `evidence`, `extract`, `finetune`, `groq`, `guard`, `heldout_set`, `images`, `injection`, `judge`, `load`, `login`, `mcp_client`, `mcp_protocol`, `ocr`, `photo`, `rebuild_index`, `rerank`, `retrieval`, `scoring`, `synthesize`, `tickets`, `timing`, `vision`, …

Framework: `pytest` + `anyio` (use `@pytest.mark.anyio` for async tests, not `@pytest.mark.asyncio`).
