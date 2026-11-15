"""Unit tests for MantiClone.agent.mcp_client."""
import os
import sys

import pytest

psycopg = pytest.importorskip("psycopg")
mcp = pytest.importorskip("mcp")
from dotenv import load_dotenv  # noqa: E402
from mcp import StdioServerParameters  # noqa: E402
from mcp.client.stdio import get_default_environment  # noqa: E402

from MantiClone.agent.mcp_client import (
    MCPMaintenanceClient,
    MCPToolError,
    approve_and_create_ticket,
    extract_ticket_proposal,
)
from MantiClone.generation.schema import AnswerOut, ProposedTicket
from MantiClone.mcp_server.auth import mint_approval_token, mint_auth_token  # noqa: E402

load_dotenv()
SECRET = "[REDACTED]"
EQ = "SAN-LAB-2000"
TITLE = "Vérification switch SAN"
DESC = "Erreurs CRC détectées sur port FC-02"


@pytest.fixture
def client():
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        with psycopg.connect(os.environ["DATABASE_URL"]) as c:
            c.execute("SELECT 1 FROM maint_tickets LIMIT 1")
    except psycopg.OperationalError:
        pytest.skip("database not reachable")

    env = {
        **get_default_environment(),
        "DATABASE_URL": os.environ["DATABASE_URL"],
        "MCP_SECRET": SECRET,
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }
    params = StdioServerParameters(command=sys.executable, args=["-m", "MantiClone.mcp_server.server"], env=env)
    c = MCPMaintenanceClient(params)
    yield c

    # Cleanup any ticket created during test
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute("DELETE FROM maint_tickets WHERE created_by='client-test'")


@pytest.mark.anyio
async def test_mcp_client_history_and_open_tickets(client):
    auth = mint_auth_token("client-test", ["maintenance"], SECRET.encode())
    history = await client.get_equipment_history(EQ, auth)
    assert isinstance(history, list)
    assert len(history) >= 2
    assert any(t["ticket_id"] == "INC-104" for t in history)

    open_tickets = await client.get_open_tickets(EQ, auth)
    assert isinstance(open_tickets, list)
    assert all(t["status"] in ("open", "monitoring") for t in open_tickets)


@pytest.mark.anyio
async def test_mcp_client_invalid_auth_raises_tool_error(client):
    with pytest.raises(MCPToolError, match="malformed token"):
        await client.get_equipment_history(EQ, "invalid.token.here")


@pytest.mark.anyio
async def test_mcp_client_permission_denied_raises_tool_error(client):
    auth_guest = mint_auth_token("client-test", ["guest"], SECRET.encode())
    with pytest.raises(MCPToolError, match="no group allowed"):
        await client.get_open_tickets(EQ, auth_guest)


@pytest.mark.anyio
async def test_mcp_client_create_ticket_with_approval_and_idempotency(client):
    secret_bytes = SECRET.encode()
    auth = mint_auth_token("client-test", ["maintenance"], secret_bytes)
    approval = mint_approval_token("client-test", EQ, TITLE, DESC, secret_bytes)

    # First creation
    res1 = await client.create_ticket(EQ, TITLE, DESC, approval, auth)
    assert res1["ticket_id"].startswith("INC-")
    assert res1["duplicate"] is False
    assert res1["title"] == TITLE

    # Second creation with identical approval token (idempotency test)
    res2 = await client.create_ticket(EQ, TITLE, DESC, approval, auth)
    assert res2["ticket_id"] == res1["ticket_id"]
    assert res2["duplicate"] is True


def test_mcp_client_sync_wrappers(client):
    auth = mint_auth_token("client-test", ["maintenance"], SECRET.encode())
    history = client.get_equipment_history_sync(EQ, auth)
    assert isinstance(history, list)
    assert len(history) >= 2


def test_extract_ticket_proposal():
    # Direct model proposal
    out_with_prop = AnswerOut(
        status="answered",
        answer="Diagnostic complet.",
        citations=[{"document_id": "D1", "page": 1, "element_id": "E1"}],
        proposed_ticket=ProposedTicket(equipment_id=EQ, title="Remplacement SFP", description="Détails."),
    )
    p1 = extract_ticket_proposal(out_with_prop, "Que faire ?")
    assert p1 is not None and p1.title == "Remplacement SFP"

    # Inferred from the question: built from facts (alarm code, cited elements), never from the model's sentences
    out_inferred = AnswerOut(
        status="answered",
        answer="Le ticket doit être créé avec l'Equipment ID SAN-LAB-2000 et le titre 'Alerte AL-01 sur fabric A'.",
        citations=[{"document_id": "D1", "page": 1, "element_id": "E1"}],
    )
    p2 = extract_ticket_proposal(out_inferred, "Prépare un ticket pour l'alerte AL-01", EQ)
    assert p2 is not None
    assert p2.equipment_id == EQ
    assert p2.title == "Alerte AL-01 sur SAN-LAB-2000"
    assert "AL-01" in p2.description and "E1" in p2.description
    assert "Le ticket doit être créé" not in p2.description and "fabric A" not in p2.description


def test_approve_and_create_ticket(client, monkeypatch):
    monkeypatch.setenv("MCP_SECRET", SECRET)
    ticket = approve_and_create_ticket(
        equipment_id=EQ,
        title="Test auto-approval",
        description="Ticket créé avec succès par le helper",
        user_id="client-test",
        groups=["maintenance"],
        client=client,
    )
    assert ticket["ticket_id"].startswith("INC-")
    assert ticket["title"] == "Test auto-approval"
    assert ticket["created_by"] == "client-test"
    assert ticket["duplicate"] is False

