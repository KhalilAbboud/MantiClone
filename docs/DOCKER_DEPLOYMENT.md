# MaintiDoc - local Docker deployment

This package updates the previous Compose app for the final retained providers and administrator PDF management. It does not modify the Python runtime or test suite. Docker build/run still needs validation on the operator's machine. The native Windows release passed 1,930 tests with one skipped; that is not a container test result.

## Deployment boundary

- PostgreSQL/pgvector: existing `db` service and `pgdata` volume, same Compose project directory/name.
- Streamlit: local browser on `http://127.0.0.1:8501`, all four backend choices when enabled, Chat/Tickets and admin Documents.
- Telegram: optional `telegram` profile, shares the same corpus and local user store. Live check remains deferred.
- Ollama: stays on Windows, with existing model weights, accessible via `host.docker.internal:11434`. No duplicate Ollama container or GGUF download.
- Fine-tuning playground and MLflow: deliberately disabled inside the container. Their current implementations require a native loopback-bound Streamlit server and the playground also hardcodes localhost Ollama. Keep the existing native Windows launch instructions in FINAL_HANDOVER.md for the full five-tab demonstration. No security guard is weakened to make them appear in Docker.
- Original manuals, uploaded PDFs, figure assets, users and audit log: bind-mounted `./data`.
- Hugging Face cache: existing `hfcache` volume, not the Windows host cache. A first retrieval or indexing may download local model weights if not already cached in this volume. CPU-only torch, not GPU passthrough.
- Cloudflare quota ledger and its lock: shared `./eval/results` bind mount. Keep host app/bot stopped while running the Docker app, and never reset the ledger to bypass a quota stop. Existing historical results stay on the host, excluded from image layers.

## Prepare and build (PowerShell, repository root)

Stop the native Streamlit process and any native Telegram polling process. Keep Docker Desktop running. Preserve the existing `.env`, `data`, and database volume; do not initialize a new user or rebuild the index. Back up the old Dockerfile, docker-compose.yml and .dockerignore before extracting the patch if desired. Do not use `docker compose down -v`, `docker volume prune`, or `docker system prune --volumes`.

```powershell
$env:MAINTIDOC_MULTIAGENT="1"
$env:MAINTIDOC_GROQ_VISION="0"
$env:MAINTIDOC_CLOUDFLARE_VISION="0"
New-Item -ItemType Directory -Force eval/results | Out-Null
docker compose config --quiet
docker compose ps -a
docker compose up -d --wait --no-recreate db
docker compose build app
```

Use the same Compose project name/root as the existing pgvector database. If the expected db container is absent, inspect existing containers/volumes before continuing; do not assume an empty new volume is the correct database. `--no-recreate` preserves the existing db container. Its existing published-port mapping will remain unchanged; a fresh db created with this file uses a loopback-only port. The new app always binds its published port to loopback.

The build may download dependencies and take significant disk space; CPU-only install reuses the previous uv strategy. Do not rebuild a working image repeatedly. The existing `.env` supplies `POSTGRES_PASSWORD`, `MCP_SECRET`, `GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`; Compose replaces the host database/ollama endpoints with container-appropriate ones. Existing model/budget overrides are passed through for the retained backends. If a password requires URL escaping, set `DOCKER_DATABASE_URL` in the private `.env` to the correct percent-encoded `postgresql://...@db:5432/manticlone` URL. Never print `docker compose config` without `--quiet` or share inspection output containing secrets. The default local user and audit paths are retained; if you deliberately customized those paths, adjust the container mappings privately.

## Read-only preflight, then launch

```powershell
docker compose run --rm --no-deps app python scripts/check_release.py --db
```

Expect the original manuals plus the additional uploaded PDF and their complete text embeddings, with the existing administrator account. An MLflow/test-database skip is expected here; no test database, model API or inference is needed. Stop if the corpus is missing, permissions fail, or the preflight reports FAIL. On Linux, bind-mounted data and eval/results must be writable by container UID 1000; do not make the whole repo world-writable. On Windows, verify Docker Desktop file sharing if access fails. Original figure paths should be repository-relative; absolute Windows paths in the old index need inspection before photo tests. Do not rebuild the original index merely to launch.

```powershell
docker compose up -d --no-build --no-deps app
docker compose ps
docker compose logs --tail 60 app
```

Open http://127.0.0.1:8501. Log in with the existing account, verify admin Documents, manual list and the multiagent disabled PDF dropdown. One zero-model-call safety check is sufficient: `Que signifie AL-03 ?` should escalate. No cloud benchmark is needed. An HTTP healthcheck verifies Streamlit availability, not answer correctness or provider credentials.

For Ollama, the host service must already be reachable from Docker. If not, keep the cloud backend or configure host Ollama access narrowly for Docker Desktop; do not expose an unauthenticated Ollama API publicly. A first retrieval in Docker may warm its own embedding cache, independent of the laptop process.

## Optional Telegram profile

Only start once the existing private-chat mapping and token are configured and the host bot is stopped:

```powershell
$env:MAINTIDOC_TELEGRAM_BACKEND="multiagent"
$env:MAINTIDOC_TELEGRAM_TICKETS="1"
docker compose --profile telegram up -d --no-build telegram
docker compose --profile telegram logs --tail 40 telegram
```

The bot uses the same locally built `maintidoc:local` image, with no public port and no Streamlit healthcheck. The Telegram service is not started by the normal app command. Starting the bot contacts Telegram; it does not verify the live message/ticket flow by itself. Stop it via `docker compose --profile telegram stop telegram`.

## Stop and return to the full native demonstration

```powershell
docker compose --profile telegram stop telegram app
```

Leave `db` running. Then follow FINAL_HANDOVER.md to start native Streamlit with both optional demos. Do not start a second Streamlit server on the same published port. No data deletion or database reindex is involved.
