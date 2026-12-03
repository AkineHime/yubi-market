# Reproducible build: base image and uv pinned by digest, Python deps installed from uv.lock (--frozen).
FROM python:3.12.15-slim-bookworm@sha256:6a0e06f5ba0b373d051aabd3fffb9b873f27f9a2a3a14bcbe37dee6f0e3bbc70

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_FROZEN=1 \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# 1. dependencies only (cached layer)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project

# 2. project
COPY src ./src
COPY configs ./configs
COPY tests ./tests
RUN uv sync --frozen

# Default: full test suite, then the end-to-end evaluation on sample scenarios.
# Reports land in /app/reports (mount a volume to keep them).
CMD ["sh", "-c", "uv run --frozen pytest -q && uv run --frozen mm run --seeds 8 --random-worlds 16 --tour-seeds 3"]
