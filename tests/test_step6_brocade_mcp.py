"""Real MCP protocol smoke test on the dedicated test database only."""
import os
import secrets
import sys

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("mcp")
from mcp import StdioServerParameters
from mcp.client.stdio import get_default_environment
from MantiClone.agent.mcp_client import MCPMaintenanceClient, MCPToolError
from MantiClone.mcp_server.auth import mint_approval_token, mint_auth_token


def test_brocade_ticket_protocol_and_asset_isolation(ticket_db_url):
    suffix = secrets.token_hex(5).upper()
    asset = f"BROCADE-G620-TEST-{suffix}"
    operator = f"brocade-test-{suffix}"
    secret = secrets.token_urlsafe(32)
    client = MCPMaintenanceClient(StdioServerParameters(
        command=sys.executable, args=["-m", "MantiClone.mcp_server.server"],
        env={**get_default_environment(), "DATABASE_URL": ticket_db_url,
             "MCP_SECRET": secret, "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    ))
    auth = mint_auth_token(operator, ["maintenance"], secret.encode())
    guest = mint_auth_token(operator, ["visiteur"], secret.encode())
    title, description = "Brocade protocol test", "Synthetic test record, not a real maintenance incident."
    token = mint_approval_token(operator, asset, title, description, secret.encode())
    try:
        assert client.get_equipment_history_sync(asset, auth) == []
        with pytest.raises(MCPToolError):
            client.create_ticket_sync(asset, title, description, token, guest)
        with pytest.raises(MCPToolError):
            client.create_ticket_sync(asset, title, description + " edited", token, auth)
        first = client.create_ticket_sync(asset, title, description, token, auth)
        replay = client.create_ticket_sync(asset, title, description, token, auth)
        assert first["equipment_id"] == asset and first["title"] == title
        assert first["description"] == description and first["duplicate"] is False
        assert replay["ticket_id"] == first["ticket_id"] and replay["duplicate"] is True
        assert [t["ticket_id"] for t in client.get_open_tickets_sync(asset, auth)] == [first["ticket_id"]]
        assert first["ticket_id"] not in {t["ticket_id"] for t in client.get_equipment_history_sync("SAN-LAB-2000", auth)}
    finally:
        with psycopg.connect(ticket_db_url) as conn:
            conn.execute("DELETE FROM maint_tickets WHERE created_by=%s", (operator,))
