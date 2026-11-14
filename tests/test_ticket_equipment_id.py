"""Equipment ids are matched in full: a trailing newline or other suffix must not slip through."""
import pytest

from MantiClone.mcp_server.tickets import _check_equipment


def test_valid_ids_pass():
    for ok in ("SAN-LAB-2000", "SW-01", "A1B"):
        _check_equipment(ok)


@pytest.mark.parametrize("bad", ["SAN-LAB-2000\n", "SAN-LAB-2000 ", "san-lab-2000", "AB", "-SAN", "X" * 41, "", None, "SAN;DROP"])
def test_bad_ids_are_rejected(bad):
    with pytest.raises(ValueError):
        _check_equipment(bad)
