"""MCP client: connects to the MantiClone stdio MCP server and provides tool methods."""
from __future__ import annotations

import asyncio
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from dotenv import load_dotenv
from mcp import Client, StdioServerParameters
from mcp.client.stdio import get_default_environment
from pydantic import ValidationError


def _run(coro):
    """asyncio.run, but safe when a loop already runs in this thread (Streamlit, notebooks)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


class MCPToolError(Exception):
    """Raised when an MCP tool invocation fails or is rejected."""
    pass


def default_server_params() -> StdioServerParameters:
    """Builds the StdioServerParameters for launching MantiClone.mcp_server.server."""
    from MantiClone.mcp_server.auth import secret_from_env

    load_dotenv()
    secret_from_env()  # fail now (AuthError) on a missing/short secret instead of signing with an empty key
    env = {
        **get_default_environment(),
        "DATABASE_URL": os.environ.get("DATABASE_URL", ""),
        "MCP_SECRET": os.environ.get("MCP_SECRET", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "MantiClone.mcp_server.server"],
        env=env,
    )


class MCPMaintenanceClient:
    """Client for the MaintiDoc maintenance MCP server."""

    def __init__(self, params: StdioServerParameters | None = None) -> None:
        self.params = params or default_server_params()

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Call an MCP tool asynchronously."""
        async with Client(self.params) as client:
            res = await client.call_tool(tool_name, arguments)

        if res.is_error:
            error_msg = " ".join(c.text for c in res.content if hasattr(c, "text")) or "Unknown MCP error"
            raise MCPToolError(error_msg)

        # Structured content returned by FastMCP / MCPServer
        if hasattr(res, "structured_content") and res.structured_content:
            if isinstance(res.structured_content, dict) and "result" in res.structured_content:
                return res.structured_content["result"]
            return res.structured_content
        # Fallback to text content
        return " ".join(c.text for c in res.content if hasattr(c, "text"))

    async def get_equipment_history(self, equipment_id: str, auth_token: str) -> list[dict[str, Any]]:
        """Returns past interventions of one equipment, most recent first."""
        result = await self.call_tool("get_equipment_history", {
            "equipment_id": equipment_id,
            "auth_token": auth_token,
        })
        return result if isinstance(result, list) else []

    async def get_open_tickets(self, equipment_id: str, auth_token: str) -> list[dict[str, Any]]:
        """Returns open or monitored tickets of one equipment."""
        result = await self.call_tool("get_open_tickets", {
            "equipment_id": equipment_id,
            "auth_token": auth_token,
        })
        return result if isinstance(result, list) else []

    async def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        auth_token: str,
    ) -> dict[str, Any]:
        """Creates a ticket requiring an approval token bound to content."""
        result = await self.call_tool("create_ticket", {
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "approval_token": approval_token,
            "auth_token": auth_token,
        })
        return result if isinstance(result, dict) else {}

    # Synchronous helpers for non-async environments (Streamlit, synchronous graph nodes)
    def call_tool_sync(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        return _run(self.call_tool(tool_name, arguments))

    def get_equipment_history_sync(self, equipment_id: str, auth_token: str) -> list[dict[str, Any]]:
        return _run(self.get_equipment_history(equipment_id, auth_token))

    def get_open_tickets_sync(self, equipment_id: str, auth_token: str) -> list[dict[str, Any]]:
        return _run(self.get_open_tickets(equipment_id, auth_token))

    def create_ticket_sync(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        auth_token: str,
    ) -> dict[str, Any]:
        return _run(self.create_ticket(equipment_id, title, description, approval_token, auth_token))


def approve_and_create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    user_id: str = "technicien",
    groups: list[str] | None = None,
    client: MCPMaintenanceClient | None = None,
) -> dict[str, Any]:
    """Mints human approval and auth tokens, and creates the ticket via MCP."""
    from MantiClone.mcp_server.auth import mint_approval_token, mint_auth_token, secret_from_env

    secret = secret_from_env()
    if not user_id or not groups:  # never default to a privileged group
        raise ValueError("user_id and groups are required")
    target_groups = groups
    auth_token = mint_auth_token(user_id, target_groups, secret)
    approval_token = mint_approval_token(user_id, equipment_id, title, description, secret)

    mcp = client or MCPMaintenanceClient()
    return mcp.create_ticket_sync(equipment_id, title, description, approval_token, auth_token)


def proposal_is_safe(proposal: Any, known_equipment_id: str | None) -> bool:
    """A proposal is untrusted model output: it may only target the equipment the request is about."""
    return proposal is not None and (not known_equipment_id or proposal.equipment_id == known_equipment_id)


def extract_ticket_proposal(
    final_answer: Any,
    question: str,
    equipment_id: str | None = None,
) -> Any | None:
    """The model's proposed ticket, or a draft when the technician asked for one and the equipment is KNOWN.
    Always a draft: nothing is created until a person approves the exact content."""
    from MantiClone.generation.schema import ProposedTicket

    if getattr(final_answer, "proposed_ticket", None):
        return final_answer.proposed_ticket
    if not equipment_id or getattr(final_answer, "status", None) != "answered":
        return None  # no default equipment, no ticket from a refusal/clarification
    if not any(k in question.lower() for k in ("ticket", "créer un ticket", "creer un ticket")):
        return None
    text = getattr(final_answer, "answer", "").strip()
    m = re.search(r"titre\s+['\"]([^'\"]+)['\"]", text, re.IGNORECASE)
    title = m.group(1) if m else f"Alerte maintenance sur {equipment_id}"
    try:
        return ProposedTicket(equipment_id=equipment_id, title=title[:120],
                              description=(text or "Intervention requise.")[:2000])
    except ValidationError:
        return None
