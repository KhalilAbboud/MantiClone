# Step 9A — MaintiDoc Telegram client

This is a local, private, read-only text-QA demonstration. It adds a separate Python process, not a new Streamlit tab, and uses the existing `MantiClone.agent.app_support.run_request`, existing local `UserStore` groups and `AuditLog`. It adds no dependencies and does not change the database, graph, Streamlit, MLflow or QLoRA.

## Setup on Windows (PowerShell, repository root)

1. Create a dedicated bot with the official [@BotFather](https://t.me/BotFather) using `/newbot`. Choose a display name and a unique bot username ending in `bot`. Disable adding it to groups in BotFather's settings if available. Do not reuse a bot that has a webhook or another poller.
2. Open the project's existing `.env` (`notepad .env`) and add the following line, replacing the placeholder locally, without quotes around the real token. Do not share it, paste it in a chat, or commit it. The repository already ignores `.env` and `data/`.

```dotenv
TELEGRAM_BOT_TOKEN=YOUR_PRIVATE_BOT_TOKEN
```

3. Run the offline tests and start ID discovery:

```powershell
uv run python -m pytest -q tests/test_step9a_telegram.py tests/test_step9a_telegram_fix.py tests/test_step9a_manual_selector.py
uv run python telegram_bot.py --identify
```

Wait for `Ready. Send a new message now.` Open your own bot in Telegram and send `/id` (or `/start`). The bot replies with your numeric Telegram user ID, with no RAG calls and no access to the database. Stop the process using Ctrl+C.

4. List the existing MaintiDoc usernames (no passwords or tokens printed):

```powershell
$env:PYTHONPATH="src"
uv run python scripts/manage_users.py list
```

5. In `.env`, add the administrator-managed mapping, replacing the example numeric ID and the account name with your real Telegram ID and an existing MaintiDoc username. This mapping grants that Telegram account the same permissions as the named local account, so verify both carefully. For multiple accounts, use a JSON object with additional entries; never assign roles or user IDs based on text sent to the bot.

```dotenv
MAINTIDOC_TELEGRAM_USERS='{"123456789":"tech1"}'
MAINTIDOC_TELEGRAM_BACKEND=groq
```

Groq is the initial default; `ollama` is the other supported backend for this step. Keep the existing database and provider configuration. Start the same pgvector service used by Streamlit; the bot does not require Streamlit or MLflow to be running. The existing MCP service must be available if required by the configured agent runtime.

6. Start the bot:

```powershell
uv run python telegram_bot.py
```

After `Ready`, send `/start` to display the native manual selector. Choose **Automatique**, **Brocade G620** or **SAN-MAN-001** using the reply keyboard, then type a fresh question. The checkmark and confirmation identify the active manual. For example, select **SAN-MAN-001** and ask `What does the orange LED mean?`. The next question also uses SAN until you change the selection. Verify the answer and citations.

- `/manual` or `/start` reopens the selector without resetting the current selection. Use Telegram's keyboard toggle to switch between the manual buttons and the regular typing keyboard if needed.
- `/san`, `/brocade` and `/auto` without a question are equivalent to the buttons. `/san <question>`, `/brocade <question>` and `/auto <question>` override the scope for that single question only.
- The selection is kept separately for each authorized Telegram user in memory and resets to Automatique on bot restart. Auto retains the existing router (Brocade for generic questions, SAN for named legacy references). Explicit routing conflicts are still handled by the graph. Selecting a manual never grants permission to access it.
- Changing manual and standalone greetings do not call the models. `/help` lists the commands. Stop with Ctrl+C.

## Security and limitations

- Private chats only; group/channel messages are ignored. Only explicitly mapped Telegram IDs can call the agent. Existing local account groups are reloaded for every request and rechecked before sending an answer. Removing a local account revokes its access; changing the mapping requires restarting the bot. The Telegram ID mapping is a separate administrator-approved authentication route, not a password login. Protect your Telegram account.
- Telegram bot conversations are not end-to-end encrypted. Use only public/synthetic/approved demo documents and questions; never send credentials, confidential maintenance information or sensitive photos. Forward protection and disabled link previews are not a substitute for confidentiality.
- Plain text answers, status, citations and limits only. No images, file download, ticket approval/creation, conversational history, or backend selector in this initial client. Manual preferences are not conversation history. No model call in ID-discovery mode. No raw API error bodies or tokens are printed by the bot.
- Metadata-only agent audit records are written to `data/telegram_audit.jsonl`. This is separate from the Streamlit audit file; the existing audit implementation is reused.
- Local long polling (`getUpdates`) uses HTTPS outbound to Telegram: no port forwarding or public webhook needed. Run only one instance for a dedicated bot. Old pending messages are discarded on each launch to avoid replay and unexpected provider charges. Wait for `Ready` and send a new message. The local machine, required services and internet must stay available; Ctrl+C stops the bot. Requests are processed sequentially. Provider charges/limits still apply. This is not 24/7 cloud hosting.
- For conflict 409, stop any other poller and verify the bot has no active webhook. Do not remove a webhook belonging to another application. For unauthorized 401, check the token locally (or regenerate it in BotFather if exposed). Do not print the token or send screenshots containing it.

## Validation

Offline tests use fake Telegram responses, the agent and user store. They test authorization and revocation, command routing, citations, status filtering, bounded messages, sanitized API failures, polling offsets, manual reply-keyboard payloads, per-user scope isolation and one-request overrides. Real Telegram, Groq, the local pgvector database and MCP are not exercised by these tests. Validate with a dedicated demo bot locally before adding photos, ticket workflows or persistent hosting.

Official reference: https://core.telegram.org/bots/api
