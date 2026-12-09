"""Export four existing, local demo images for Telegram's Step 9B smoke test.
No inference, no cloud requests, no DB writes. Run from the repository root.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from telegram_bot import MAX_IMAGE_BYTES, normalize_image, parse_users

FIGURES = (
    ("02_SAN_architecture", "SAN-MAN-001", 2, "FIG-01"),
    ("03_Brocade_port_LEDs", "BROCADEG620", 65, "FIG-27"),
    ("04_Brocade_power_fan", "BROCADEG620", 77, "FIG-31"),
)


def image_bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        return normalize_image(handle.read(MAX_IMAGE_BYTES + 1))


def export_cases(conn, groups, fetch, *, panel=Path("data/demo/panel_AL-01.png"),
                 output=Path("data/telegram_image_tests")):
    """Use the existing ACL-checked element lookup and indexed figure files."""
    if not groups:
        raise PermissionError("Mapped account has no groups.")
    if not panel.is_file():
        raise FileNotFoundError("Generate the demo panel with scripts/make_demo_photos.py first.")
    images = [("01_SAN_AL01", image_bytes(panel))]
    for name, document, page, element in FIGURES:
        row = fetch(conn, groups, document, element)
        if not row or row.get("modality") != "figure" or row.get("page") != page or not row.get("image_path"):
            raise ValueError(f"Required authorized figure unavailable: {document}/{element} p.{page}")
        path = Path(row["image_path"])
        if not path.is_file():
            raise FileNotFoundError(f"Indexed figure file missing: {document}/{element}")
        images.append((name, image_bytes(path)))
    # Resolve all four before writing any files, to avoid an incomplete fixture set.
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in images:
        target = output / (name + (".png" if data.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"))
        target.write_bytes(data)
        written.append(target)
    return written


def main():
    from dotenv import load_dotenv
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", help="Existing mapped MaintiDoc username; optional for one mapped account.")
    args = parser.parse_args()
    try:
        mapped = set(parse_users(os.environ.get("MAINTIDOC_TELEGRAM_USERS", "")).values())
        account = args.account or (next(iter(mapped)) if len(mapped) == 1 else None)
        if account not in mapped:
            raise ValueError("Choose a mapped account with --account USERNAME.")
        from MantiClone.agent.login import UserStore
        from MantiClone.agent.app_support import fetch_element
        from MantiClone.ingest.load import connect
        groups = UserStore().list_users().get(account)
        if not groups:
            raise PermissionError("Mapped account missing or has no groups.")
        with connect() as conn:
            files = export_cases(conn, groups, fetch_element)
        print("Four demo images exported:")
        for path in files:
            print(path)
        return 0
    except Exception as exc:
        # Do not print connection errors or paths from the database.
        print(f"Export failed ({type(exc).__name__}). Check demo panel, database, indexed figures and mapped account.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
