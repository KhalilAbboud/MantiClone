# syntax=docker/dockerfile:1
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# OCR for the figures (rebuild_index.py): Tesseract with the French data
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock* ./
# The project itself is not installed (the package dir is src/MantiClone, PYTHONPATH points at src, as on the laptop).
# CPU-only torch: the default Linux wheel pulls ~3 GB of CUDA libraries, so those pins are dropped and the CPU wheel is used.
RUN uv export --no-hashes --no-dev --no-emit-project -o /tmp/requirements.txt \
    && grep -viE '^(nvidia-|cuda-|triton)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && uv pip install --system --no-cache --torch-backend cpu -r /tmp/requirements-cpu.txt

COPY src ./src
COPY prompts ./prompts
COPY scripts ./scripts
COPY eval ./eval
COPY db ./db
COPY app.py ./

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
# data/ (users, audit log, the manual, caches) is a bind mount; the Hugging Face cache is a named volume
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data "$HF_HOME" \
    && chown -R app:app /app/data /home/app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
