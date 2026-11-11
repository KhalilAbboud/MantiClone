"""MCP server (stdio). Three tools; each one authorizes the caller itself.  Run: python -m MantiClone.mcp_server.server"""
import functools
import os
from typing import Any

import psycopg
from mcp.server.mcpserver import MCPServer  # mcp 2.x: FastMCP was renamed MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import tickets
from .auth import AuthError, secret_from_env

mcp = MCPServer("maintidoc-maintenance")


def _conn() -> psycopg.Connection:
    return psycopg.connect(os.environ["DATABASE_URL"])


def _anticipated_errors(fn):
    """Denials and invalid input reach the caller with our own (safe) message; any other crash stays generic."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (AuthError, tickets.PermissionDenied, ValueError) as e:
            raise ToolError(str(e)) from None

    return wrapper


@mcp.tool()
@_anticipated_errors
def get_equipment_history(equipment_id: str, auth_token: str) -> list[dict[str, Any]]:
    """Past interventions of one equipment, most recent first."""
    with _conn() as conn:
        return tickets.get_equipment_history(conn, secret_from_env(), auth_token, equipment_id)


@mcp.tool()
@_anticipated_errors
def get_open_tickets(equipment_id: str, auth_token: str) -> list[dict[str, Any]]:
    """Open or monitored tickets of one equipment."""
    with _conn() as conn:
        return tickets.get_open_tickets(conn, secret_from_env(), auth_token, equipment_id)


@mcp.tool()
@_anticipated_errors
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str, auth_token: str) -> dict[str, Any]:
    """Creates a ticket. Requires an approval token minted by a human for exactly this content; usable once."""
    with _conn() as conn:
        return tickets.create_ticket(conn, secret_from_env(), auth_token, equipment_id, title, description,
                                     approval_token)


if __name__ == "__main__":
    mcp.run()
