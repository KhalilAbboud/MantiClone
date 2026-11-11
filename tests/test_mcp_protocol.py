"""The real MCP protocol: the server runs as a subprocess and is called through the SDK client."""
import asyncio
import os
import sys

import pytest

psycopg = pytest.importorskip("psycopg")
mcp = pytest.importorskip("mcp")
from dotenv import load_dotenv  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.client.stdio import get_default_environment  # noqa: E402

from MantiClone.mcp_server.auth import mint_approval_token, mint_auth_token  # noqa: E402

load_dotenv()
SECRET = "protocol-test-secret-0123456789"
EQ, TITLE, DESC = "SAN-LAB-2000", "Test via MCP", "Ticket créé par le test de protocole"


@pytest.fixture
def server():
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        with psycopg.connect(os.environ["DATABASE_URL"]) as c:
            c.execute("SELECT 1 FROM maint_tickets LIMIT 1")
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    env = {**get_default_environment(), "DATABASE_URL": os.environ["DATABASE_URL"], "MCP_SECRET": SECRET,
           "PYTHONPATH": os.environ.get("PYTHONPATH", "")}  # the SDK's safe default env also works on Windows
    params = StdioServerParameters(command=sys.executable, args=["-m", "MantiClone.mcp_server.server"], env=env)
    yield params
    with psycopg.connect(os.environ["DATABASE_URL"]) as c:  # the server commits for real: clean up what the test made
        c.execute("DELETE FROM maint_tickets WHERE created_by='protocol-test'")


def call(params, name, args):
    async def go():
        async with Client(params) as client:
            return await client.call_tool(name, args)
    return asyncio.run(go())


def text(result):
    return " ".join(c.text for c in result.content if hasattr(c, "text"))


def test_the_three_tools_are_exposed_with_the_expected_arguments(server):
    async def go():
        async with Client(server) as client:
            return (await client.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {"get_equipment_history", "get_open_tickets", "create_ticket"}
    assert set(tools["create_ticket"].input_schema["properties"]) == {
        "equipment_id", "title", "description", "approval_token", "auth_token"}


def test_reading_works_with_a_valid_token_and_is_refused_without_one(server):
    auth = mint_auth_token("protocol-test", ["maintenance"], SECRET.encode())
    ok = call(server, "get_equipment_history", {"equipment_id": EQ, "auth_token": auth})
    assert not ok.is_error and {"INC-104", "INC-117"} <= {t["ticket_id"] for t in ok.structured_content["result"]}
    nope = call(server, "get_equipment_history", {"equipment_id": EQ, "auth_token": "garbage"})
    assert nope.is_error and "malformed token" in text(nope)  # our own safe message reaches the caller
    wrong = call(server, "get_open_tickets", {"equipment_id": EQ, "auth_token": mint_auth_token("x", ["other"], SECRET.encode())})
    assert wrong.is_error and "no group allowed" in text(wrong)


def test_creation_needs_an_approval_bound_to_the_content_and_is_idempotent_over_the_wire(server):
    secret = SECRET.encode()
    auth = mint_auth_token("protocol-test", ["maintenance"], secret)
    args = {"equipment_id": EQ, "title": TITLE, "description": DESC, "auth_token": auth}
    no_approval = call(server, "create_ticket", {**args, "approval_token": "garbage"})
    assert no_approval.is_error
    edited = call(server, "create_ticket", {**args, "title": TITLE + "!",
                                            "approval_token": mint_approval_token("protocol-test", EQ, TITLE, DESC, secret)})
    assert edited.is_error and "differs from what was approved" in text(edited)

    token = mint_approval_token("protocol-test", EQ, TITLE, DESC, secret)
    first = call(server, "create_ticket", {**args, "approval_token": token})
    again = call(server, "create_ticket", {**args, "approval_token": token})
    assert not first.is_error and first.structured_content["duplicate"] is False
    assert again.structured_content["ticket_id"] == first.structured_content["ticket_id"]
    assert again.structured_content["duplicate"] is True
