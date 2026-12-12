# syntax=docker/dockerfile:1
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# CPU-only inference/retrieval dependencies and the existing local OCR path.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Preserve the existing CPU-wheel installation strategy; do not install a second Ollama server.
RUN uv export --locked --no-hashes --no-dev --no-emit-project -o /tmp/requirements.txt \
    && grep -viE '^(nvidia-|cuda-|triton)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && uv pip install --system --no-cache --torch-backend cpu -r /tmp/requirements-cpu.txt \
    && rm -f /tmp/requirements.txt /tmp/requirements-cpu.txt

COPY src ./src
COPY prompts ./prompts
COPY scripts ./scripts
COPY db ./db
COPY providers ./providers
# Runtime quota/support modules only; historical datasets, results and MLflow remain on the host.
COPY eval/*.py ./eval/
COPY app.py telegram_bot.py telegram_tickets.py ./

ENV PYTHONPATH=/app/src:/app \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/eval/results "$HF_HOME" \
    && chown -R app:app /app/data /app/eval/results /home/app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
