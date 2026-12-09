# Step 9C: Telegram backend selector

## Changes

Install after Step 9B. The native manual keyboard gains `Changer de backend` when multiple backends are configured. `/backend` also opens the backend menu; select a provider and the bot returns to the manual keyboard, displaying both active settings. `/backend groq` (or another available backend name) is a shortcut. Both text and photo requests use the selected runner. `/san`, `/brocade`, and `/auto` continue to work as before. Backend and manual preferences are independent for each authorized Telegram ID and reset on restart; revocation clears preferences. Switching does not call a model.

The bot uses the same runner entry points as Streamlit: Ollama and Groq via `MantiClone.agent.app_support.run_request`, and the existing Cloudflare, NVIDIA, Gemini, Gemma, Z.ai and OpenRouter modules via their individual `run_request` functions. Provider-specific model configuration, quotas, verification, and vision behavior are unchanged. There is no automatic provider fallback. This is backend selection, not the planned multi-agent router.

## Configuration

The current `.env` is not overwritten. `MAINTIDOC_TELEGRAM_BACKEND=groq` remains the default on restart (or choose another available backend). Ollama is a local option, unless excluded by an optional admin allowlist. The bot lists cloud providers only if their required credential variables are nonempty and their runner modules can be imported. These are configuration checks, not live health checks or guarantees of quota/model availability. Ollama needs its usual local service and model. If a configured default is unavailable, startup stops rather than silently choosing another backend. The startup console lists only provider names, not credentials.

| Backend | Required existing credential variables |
|---|---|
| ollama | None |
| groq | GROQ_API_KEY |
| cloudflare | CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN |
| nvidia | NVIDIA_API_KEY |
| gemini | GEMINI_API_KEY |
| gemma | GEMINI_API_KEY |
| zai | ZAI_API_KEY |
| openrouter | OPENROUTER_API_KEY |

Optional: restrict the available Telegram backends in `.env`, for example:

```dotenv
MAINTIDOC_TELEGRAM_BACKENDS=ollama,groq,cloudflare
MAINTIDOC_TELEGRAM_BACKEND=groq
```

Omit `MAINTIDOC_TELEGRAM_BACKENDS` to offer all configured and importable runners. Restart after configuration changes. Provider credentials, model IDs and quota settings remain in the existing configuration. No new API key is needed for this patch. Only approved demonstration data should be sent to cloud providers; images may be transmitted if the selected provider's own cloud vision flag is enabled. `MAINTIDOC_GROQ_VISION=0` controls Groq only. Do not enable cloud vision for confidential photos. No changes to Streamlit, database, dependencies or RAG logic.

## Validation

From the repository root:

```powershell
uv run python -m pytest -q tests/test_step9a_telegram.py tests/test_step9a_telegram_fix.py tests/test_step9a_manual_selector.py tests/test_step9b_telegram_images.py tests/test_step9c_telegram_backends.py
```

Expected: 216 passing offline tests (173 existing, 43 new). Tests use fake Telegram, provider runners and credentials, and actual local image normalization. Live Telegram, real provider responses and the full repository regression have not been run in this environment.

```powershell
uv run python telegram_bot.py
```

Send `/start` to refresh the keyboard. Select Brocade G620, tap `Changer de backend`, and select Cloudflare if configured. Ask `How many Fibre Channel ports does the Brocade G620 support?` Expect 48 SFP+ and 4 QSFP ports (52 total), with manual citations. The progress message should show `Brocade G620 · Cloudflare`. Switch back to Groq and confirm the same manual remains active. Select SAN-MAN-001 and test `What does AL-01 mean?` with an available backend; expected degraded FC path, orange LED, p. 5. An optional repeat of a Step 9B photo test verifies the selected backend's image path. A provider failure should not trigger a request to another provider. Responses and quota availability may vary; if a request fails, inspect the sanitized backend and reason in the console.
