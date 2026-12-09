# Step 9D: incident eligibility and concise ticket titles

Apply after Step 9D ticket quality. The source versions used for this patch
match the repository after the ticket-quality patch. Extract the ZIP at the
repository root with the bot stopped. It replaces three source files and two
existing test files and adds a new test file. Back up any local edits to those
files before extracting. It does not edit `.env`, remove providers, modify
existing tickets, write to the database, or execute Git commands.

## Behavior

- Natural French/English operator-reported symptoms can be recognized without
  an `Incident:` prefix. Explicit incident labels remain the conservative
  fallback for wording the local rules do not recognize.
- General questions, specifications, diagram identification, hypothetical
  faults and unconfirmed image observations are not eligible for a Telegram
  ticket button. A caption reporting an actual symptom can be eligible.
- A direct request to create a ticket can be eligible, but it is still labeled
  a consultation unless a symptom is reported. The `/ticket` command needs an
  eligible preceding answer; it does not bypass the rule.
- An eligible response must be answered, cited, limited to one supported
  manual and available to an authenticated maintenance-group user. An already
  identified asset must be eligible. A missing asset can be entered in the
  existing ticket workflow.
- The shared builder uses a shorter incident title and separates reported
  symptoms from the original question and filtered cited documentary context.
  SAN alarm codes in incident titles come from the operator's report, not OCR
  or model proposals. Streamlit shares the improved drafts but retains its
  explicit Tickets workspace and existing deliberate consultation workflow.
- No extra LLM calls or new dependencies. These are conservative deterministic
  French/English rules, not general semantic classification. Some natural
  wording may be missed; use `Incident: <actual symptom>` on its own line.
- Previous pending approvals are invalidated on a new question, greeting,
  manual/backend change, restart, or expiry as appropriate. A Telegram client
  may still display a stale keyboard until its next response; its buttons
  cannot bypass the server-side checks.
- Human approval, exact-content verification, permissions, expiry, MCP and
  audit logging remain in the existing path. No automatic ticket writes.

## Run tests

```powershell
uv run python -m pytest -q tests/test_step9a_telegram.py tests/test_step9a_telegram_fix.py tests/test_step9a_manual_selector.py tests/test_step9b_telegram_images.py tests/test_step9c_telegram_backends.py tests/test_step9d_telegram_tickets.py tests/test_ticket_draft.py tests/test_step9d_ticket_quality.py tests/test_step9d_ticket_eligibility.py
```

Sandbox result: 396 passed using the previous isolated runtime/helper harness,
with fake external services. This is not the full repository regression and
not a live Telegram/MCP/database test.

## Live validation

```powershell
$env:MAINTIDOC_TELEGRAM_TICKETS="1"
uv run python telegram_bot.py
```

Select SAN, then send each of the following separately:

1. What does AL-01 mean? (normal answer; no ticket button)
2. Je vois orange et alarme al-01 affiche sur controleur A, que dois je verifie ?
   (ticket button if the answer is complete and cited)
3. Prepare a ticket for the second answer. If prompted, provide the actual
   asset identifier (e.g. `/ticket SAN-LAB-2000` for the synthetic demo).
   Inspect the title: `Incident — AL-01 · Contrôleur A · Orange`.
   The description retains the reported wording and cited documentary context.
   Cancel or approve only after reviewing the full content.
4. What does this diagram represent? (no ticket button)

The old INC-211, INC-212 and INC-213 records are not changed by this patch.
