# finrag web app, CPU only (M8). Build and run with docker compose (see README "Deploy").
#
# Two stages: the first resolves the locked dependencies with uv (CPU PyTorch on Linux, see
# pyproject.toml); the second copies only the finished virtual environment, so uv, caches and
# build files never reach the image that runs.

FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Dependencies first: this layer is reused as long as pyproject.toml and uv.lock do not change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /data/hf /data/storage && chown -R app:app /data
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY scripts ./scripts
# HF_HOME: the embedding model (~1.2 GB) is downloaded on the first start into the /data volume,
# not baked into the image. FINRAG_STORAGE_DIR: uploaded PDFs, same volume.
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf FINRAG_STORAGE_DIR=/data/storage
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "finrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
