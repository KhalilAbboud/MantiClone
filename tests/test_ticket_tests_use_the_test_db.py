"""Rule: tests that write tickets never touch the dev database (it burns ticket numbers and could keep junk rows)."""
import re
from pathlib import Path

TICKET_TESTS = ("test_tickets.py", "test_mcp_protocol.py", "test_mcp_client.py")
DEV_URL = re.compile(r'os\.environ(?:\[|\.get\()\s*["\']DATABASE_URL["\']')


def test_ticket_writing_tests_read_no_dev_database_url():
    here = Path(__file__).parent
    offenders = [n for n in TICKET_TESTS if DEV_URL.search((here / n).read_text(encoding="utf-8"))]
    assert offenders == [], f"use the ticket_db_url fixture (TEST_DATABASE_URL) instead: {offenders}"
    assert all("ticket_db_url" in (here / n).read_text(encoding="utf-8") for n in TICKET_TESTS)
