# Milestone 12: CounterDesk web app. No torch: embeddings run through ONNX (fastembed).
FROM python:3.13-slim

# uv from its official image (pin a version, e.g. :0.12, once the first build works)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    COUNTERDESK_MODEL_CACHE=/app/models \
    HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app

# 1. Dependencies only: this layer is reused until pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-install-project

# 2. The app and its fictional data (no .env, no evals, no scripts: see .dockerignore)
COPY src ./src
COPY data/sops ./data/sops
COPY data/sample_stock.csv ./data/sample_stock.csv
RUN uv sync --locked --no-default-groups

# 3. Bake the embedding model and the SOP index into the image: nothing downloads at start-up
RUN python -c "from counterdesk.vectorstore import build_collection; print('chunks stored:', build_collection())"

# 4. Run as a normal user, not root
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

# Render sets PORT; one worker keeps memory low (rate limits and cache live in this one process)
EXPOSE 8000
CMD ["sh", "-c", "uvicorn counterdesk.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]