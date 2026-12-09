# Step 9D corrective patch: ticket content quality

## Apply

Stop the Telegram bot and any Streamlit process. Extract the ZIP into the repository root. Run:

```powershell
uv run python scripts/apply_step9d_ticket_quality.py
```

The installer preflights all existing source/test edits before replacing files. Use `--check` for preflight only. It is idempotent. It does not change `.env`, dependencies, Git, database records, schemas, prompts, or the approval/MCP service. It updates the shared ticket builder and its Streamlit/Telegram integration, plus affected test expectations. The installer itself can be removed at the planned repository cleanup stage.

## What changes

A documentary question no longer becomes a report of an observed fault. It is labeled `Consultation` and explicitly states no observed incident was declared. A technician may still deliberately approve and persist such a documentary consultation in the existing ticket table. The existing INC identifier scheme is unchanged.

For an actual incident report, begin the question with `Incident:`, `Symptom:`, or `Symptôme :` and put the observed symptom on its own first line. Follow it with a diagnostic question. The title is derived from the report, not from an invented diagnosis. The description contains the equipment identifier, reported symptom, cited document/page/element references, relevant history IDs, and a bounded excerpt of the already-produced cited answer when safe. The excerpt is documentary context, not a confirmed diagnosis. Explicit answer limitations are retained when context is included. The model's own proposed ticket is not copied. Obvious unsafe text and configured secrets are filtered; this is not a complete DLP or prompt-injection guarantee. Long context may be omitted rather than truncate important limitations.

No new LLM call is made. Human approval, asset/permission checks, exact-content hashing, expiring Telegram confirmation, and MCP write logic are unchanged. No obsolete draft status is embedded in new persisted descriptions. Old records, including INC-211 and INC-212, are not modified.

## Test

```powershell
$env:MAINTIDOC_SAN_QLORA_DEMO="0"
$env:MAINTIDOC_MLFLOW_UI="0"
uv run python -m pytest -q tests/test_ticket_draft.py tests/test_step9d_ticket_quality.py tests/test_app_support.py tests/test_app.py tests/test_ticket_asset_binding.py tests/test_step9d_telegram_tickets.py
```

An isolated Python harness (shared ticket helper subset and runtime doubles; no live services) passed 309 tests, including the previous Telegram suite and new ticket content tests. Full local runtime and regression validation are still required. Run the full suite after the targeted tests pass:

```powershell
uv run python -m pytest -q
```

## Live demonstration

```powershell
$env:MAINTIDOC_TELEGRAM_TICKETS="1"
uv run python telegram_bot.py
```

Select SAN-MAN-001 and send this synthetic demonstration incident:

```
Incident: Voyant orange et alarme AL-01 affichée sur le contrôleur A de SAN-LAB-2000.
Que dois-je vérifier ?
```

Press Préparer un ticket. Check the title and full description before approval. Cancel if the content is wrong. Approval creates a real database record. For the Brocade manual, use an explicit demonstration report about an assigned Brocade asset and ask the diagnostic question on the next line. Compare against a plain documentary question, which should be labeled Consultation rather than Incident.
