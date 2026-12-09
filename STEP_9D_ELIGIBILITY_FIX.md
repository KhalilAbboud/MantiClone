# Step 9D follow-up wording fix

Requires the previously applied step_9d_ticket_eligibility.zip. Stop the bot, extract at the repository root, and restart. Only the shared ticket builder and a new test module are included alongside this note. Back up local edits to the builder if needed.

The classifier previously missed the French follow-up "que je dois faire ?" because its pattern required the verb immediately after "que". The widened pattern supports common subject/verb order variants while still requiring a reported symptom or explicit ticket request. No approval, ACL, database, or retrieval changes. The button still requires an eligible complete cited response and enabled maintenance ticket access.

The earlier request error on "whats is AL-01 ?" is not fixed by this patch. In the offline bot test, that question reaches the RAG runner unchanged. Select SAN-MAN-001 and Groq, repeat the question, and inspect the safe console diagnostic `[Telegram] Agent failed: ...` or `[Telegram] Request exception: ...` if it fails again. Never send API keys or raw credential-bearing exceptions.

Test command:

```powershell
uv run python -m pytest -q tests/test_step9d_ticket_eligibility_fix.py tests/test_step9d_ticket_eligibility.py
```

419 tests passed in the existing isolated harness across Steps 9A-9D, including 23 new tests. No live provider, Telegram, database, or MCP writes were used. Full checkout integration remains to be tested locally.
