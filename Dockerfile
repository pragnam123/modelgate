# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Build deps for asyncpg wheels on platforms without a prebuilt wheel.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential curl \
 && rm -rf /var/lib/apt/lists/*

# Dependencies first, so source edits do not invalidate the layer.
COPY pyproject.toml README.md ./
COPY src/modelgate/__init__.py src/modelgate/__init__.py
RUN pip install --upgrade pip && pip install -e .

COPY src ./src
COPY config ./config
COPY alembic.ini ./
COPY examples ./examples
COPY scripts ./scripts

# Run unprivileged.
RUN useradd --create-home --uid 10001 modelgate && chown -R modelgate:modelgate /app
USER modelgate

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "modelgate.main:app", "--host", "0.0.0.0", "--port", "8000"]
