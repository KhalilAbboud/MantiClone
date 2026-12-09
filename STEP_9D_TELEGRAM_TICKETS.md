# Step 9D: Telegram ticket review and approval

## Scope

Adds an opt-in Telegram UI for ticket creation. The bot uses the same `MantiClone.agent.app_support` functions as Streamlit (`ticket_document`, `bind_ticket_asset`, `draft_for`, `review_ticket`, and `approve_review`). The last of these invokes the existing signed approval and authenticated MCP ticket service. The model cannot create tickets. No change to the core graph, database schema, provider clients, Streamlit, or dependencies. Ticket creation is not a provider/LLM request.

## Install and test

From the repository root, stop the running bot and extract the ZIP:

```powershell
Expand-Archive -Force "$env:USERPROFILE\Downloads\step_9d_telegram_tickets.zip" .
uv run python -m pytest -q tests/test_step9a_telegram.py tests/test_step9a_telegram_fix.py tests/test_step9a_manual_selector.py tests/test_step9b_telegram_images.py tests/test_step9c_telegram_backends.py tests/test_step9d_telegram_tickets.py
```

The isolated environment passed 266 tests and skipped one test that needs the installed MaintiDoc package. The skipped test invokes the real shared helpers on the local repo but mocks the final MCP create operation. The tests never create real tickets. Run it locally along with the other tests; expect 267 passing if the actual shared-helper contract and installed package are present. Full repository regression and live MCP writes have not been tested in the sandbox.

## Enable ticket creation

```powershell
$env:MAINTIDOC_TELEGRAM_TICKETS="1"
uv run python telegram_bot.py
```

This can also be set to `1` in the existing local `.env` (never commit it). The default is disabled. Existing provider allowlist/default settings are unchanged. Access requires the `maintenance` group in the existing user store. It uses the same database and MCP setup as the Streamlit ticket workspace. Use only a demo database and approved nonconfidential data.

## Test on the bot

1. Send `/start`, choose `SAN-MAN-001`, and ask `What does AL-01 mean on SAN-LAB-2000?` (the synthetic demo asset). A complete cited answer about a single manual is required. If the graph cannot answer the question, fix the answer before attempting a ticket.
2. Press **Préparer un ticket**. The bot shows the exact equipment, title and description from the shared deterministic draft builder, and separately sends approval/cancel buttons with a unique confirmation code. If the original request had no operator-provided asset, use `/ticket SAN-LAB-2000` for this demo (or an actual valid asset ID in authorized use). For Brocade, the example asset is `BROCADE-G620-01`. Manual/model names are not asset identifiers.
3. Press **Annuler** first. Nothing should be created. Prepare again, then press **Approuver et créer** only if you intend to create a persisted ticket in the demo database. You should get an `INC-...` confirmation.
4. Open Streamlit's Tickets tab, refresh, and check that the same ID and exact reviewed contents appear. Sending the same old confirmation text again must not create a second ticket. If the write times out or the confirmation is lost, inspect the database via the Streamlit Tickets tab before making another request. The bot never retries ticket creation.

`/cancel` cancels an active review. `/approve <code>` and `/cancel <code>` are equivalent to the uniquely coded buttons. Ticket controls are handled as plain private messages, never image captions or group messages. Confirmations are one-time, per Telegram user, valid for at most five minutes, and tied to an eligible answer no older than 15 minutes. Starting a new technical request, changing the selected manual/backend or opening the settings menus invalidates the old source and review. Restarting clears the session. The bot rechecks current account groups before review and approval; changes invalidate the snapshot. Only a confirmed service result with a ticket ID counts as success. The previous source is consumed before approval so even a delivery failure cannot replay the write. A new operator-requested ticket from a new answer is a separate operation, not global deduplication.

Ticket previews and minimal source metadata live in memory only (no image bytes, full model answers, or model-proposed ticket text retained). Existing approval audit events are written by the shared helpers using the bot's `data/telegram_audit.jsonl`. The UI does not implement free-form title/description editing or ticket-history browsing; use Streamlit for those operations. Telegram bot chats are not end-to-end encrypted.
