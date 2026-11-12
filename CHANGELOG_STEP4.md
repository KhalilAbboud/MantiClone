# 📝 Changelog & Summary of Changes — Step 4 (Connecter MCP)

## Overview
This document records all modifications made to implement, test, and integrate **Step 4: Connecter MCP** into the **MantiDoc / MantiClone** project.

---

## 1. Problem Diagnosed & Key Architectural Fix

### The Issue
- `pyproject.toml` had included `langchain-mcp-adapters>=0.3.1`.
- On Python 3.14 with `mcp>=2`, `langchain_mcp_adapters` crashed on import:
  ```text
  ImportError: cannot import name 'RequestContext' from 'mcp.shared.context'
  ```
  *(The MCP SDK removed `RequestContext` in 2.x).*

### The Solution
- Implemented `src/MantiClone/agent/mcp_client.py` using the **native official `mcp` SDK** (`from mcp import Client, StdioServerParameters`), exactly matching `tests/test_mcp_protocol.py`.
- Resolved an `anyio` `ExceptionGroup` issue on Windows: exiting the client context manager before raising `MCPToolError` ensures clean exceptions without crashing the task runner.

---

## 2. File-by-File Summary of Changes

### `src/MantiClone/agent/mcp_client.py` (New File)
- **`default_server_params()`**: Builds `StdioServerParameters` launching `MantiClone.mcp_server.server` with Windows-safe environment variables (`DATABASE_URL`, `MCP_SECRET`, `PYTHONPATH`, and inherited defaults from `get_default_environment()`).
- **`MCPMaintenanceClient`**:
  - `call_tool(tool_name, arguments)` (async)
  - `get_equipment_history(equipment_id, auth_token)`
  - `get_open_tickets(equipment_id, auth_token)`
  - `create_ticket(equipment_id, title, description, approval_token, auth_token)`
  - Synchronous wrappers: `call_tool_sync`, `get_equipment_history_sync`, `get_open_tickets_sync`, `create_ticket_sync`.
- **`approve_and_create_ticket(...)`**: Mints HMAC auth token + human approval token, connects to MCP, and executes ticket creation.
- **`extract_ticket_proposal(...)`**: Extracts structured ticket proposals from the answer or technician request.

### `src/MantiClone/generation/schema.py` (Modified)
- Added **`ProposedTicket`** model:
  ```python
  class ProposedTicket(BaseModel):
      equipment_id: str
      title: str
      description: str
  ```
- Added `proposed_ticket: ProposedTicket | None = None` to `AnswerOut`.
- **Preserved critical field order**: `answer` is first, and `status` remains strictly the **last** field so constrained decoding only commits to status after the answer is written.

### `src/MantiClone/agent/state.py` (Modified)
- Extended `AgentState` with:
  - `equipment_id: str | None` (the targeted or identified equipment)
  - `tickets: list[dict] | None` (ticket history / open tickets from MCP)

### `src/MantiClone/agent/graph.py` (Modified)
- Added `EQUIPMENT_RE = re.compile(r"\b(SAN-[A-Z0-9-]+|SW-[A-Z0-9-]+|BAIE-[A-Z0-9-]+)\b", re.IGNORECASE)`.
- Added optional `fetch_tickets: Callable[[str, dict], list[dict]] | None = None` to `Deps`.
- Added node **`enrich_mcp`**:
  - Detects equipment mentioned in the prompt or passed via state.
  - Queries `get_open_tickets` through MCP.
  - Injects tickets into state (`state["tickets"]`).
- In **`synthesize`**: Passes open tickets to observations so the model is aware of active incidents.
- Graph assembly:
  - When `fetch_tickets` is enabled: `retrieve -> enrich_mcp -> synthesize`.
  - When disabled (unit tests / fallback): `retrieve -> synthesize` (100% backward-compatible).
- Updated `run_agent(...)` signature to accept `equipment_id: str | None = None`.

### `src/MantiClone/agent/runtime.py` (Modified)
- Added **`make_fetch_tickets_fn(client)`**:
  - Connects to MCP client via `get_open_tickets_sync`.
  - Mints caller `auth_token` with secret from environment.
- Updated **`build_agent(...)`** with `mcp: bool = True` argument to automatically wire ticket fetching into the graph dependencies.

### `src/MantiClone/agent/cli.py` (Modified)
- Added CLI arguments:
  - `--equipment`: Explicit equipment identifier (e.g. `SAN-LAB-2000`).
  - `--user`: Operator ID (default `tech-cli`).
  - `--yes` / `-y`: Auto-approve proposed ticket without prompting.
  - `--no-mcp`: Disable MCP enrichment.
- Added output formatting for identified equipment and active MCP tickets.
- **Human-in-the-loop workflow**:
  - When a ticket is proposed/requested, renders an approval card:
    ```
    📋 PROPOSITION DE TICKET D'INCIDENT (Validation humaine obligatoire)
    ```
  - Interactively prompts `Approuver et créer ce ticket sur le serveur MCP ? [o/N] : `.
  - If approved: calls `approve_and_create_ticket()` and prints confirmation with ticket ID (`INC-xxx`) and idempotency status.
  - If rejected: safely aborts with no database changes.

---

## 3. Tests Added & Verification

### `tests/test_mcp_client.py` (New File — 7 Tests)
1. `test_mcp_client_history_and_open_tickets`: Verifies async retrieval of ticket history and open tickets over stdio.
2. `test_mcp_client_invalid_auth_raises_tool_error`: Verifies that malformed/tampered tokens raise `MCPToolError`.
3. `test_mcp_client_permission_denied_raises_tool_error`: Verifies RBAC denial for unprivileged groups (`guest`).
4. `test_mcp_client_create_ticket_with_approval_and_idempotency`: Verifies ticket creation with HMAC approval token + idempotent replay (`duplicate: True`).
5. `test_mcp_client_sync_wrappers`: Verifies synchronous helper execution.
6. `test_extract_ticket_proposal`: Tests extraction from both explicit model schema and inferred query.
7. `test_approve_and_create_ticket`: Verifies end-to-end token minting and ticket creation.

### `tests/test_agent.py` (Modified — +2 Tests)
- `test_mcp_enrichment_when_equipment_is_detected`: Verifies graph execution path `retrieve -> enrich_mcp -> synthesize` when equipment is mentioned in query.
- `test_mcp_enrichment_with_explicit_equipment_id`: Verifies explicit `equipment_id` flag passing.

---

## 4. Test Results

| Test File | Tests | Result |
|---|---|---|
| `tests/test_mcp_client.py` | 7 | ✅ Passed |
| `tests/test_mcp_protocol.py` | 3 | ✅ Passed |
| `tests/test_tickets.py` | 14 | ✅ Passed |
| `tests/test_agent.py` | 14 | ✅ Passed |
| `tests/test_citations.py` | 6 | ✅ Passed |
| **Total** | **44** | **44 / 44 Passed (100%)** |

---

## 5. Next Steps for Step 5: Sécurité & Gouvernance

1. **Prompt Injection Protection**:
   - Sanitize and boundary-protect inputs in `synthesize` and `gate`.
   - Protect against indirect prompt injection via untrusted ticket titles or equipment names.
2. **Audit Logging (Journalisation)**:
   - Persist execution trace, caller identity, query hashes, and MCP tool executions to an audit log.
3. **Secret Governance**:
   - Verify secrets loading and add warnings/guards if default or weak secrets are detected.

