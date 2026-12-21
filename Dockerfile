# The multi-user FastAPI server (auth + sync worker + read-only ask agent).
# All state lives in Postgres, so the image is stateless: no volumes needed.
#
#   docker compose build server
#   docker compose up -d server
FROM python:3.14-slim

# uv handles the dependency install and the project build (pyproject.toml +
# uv.lock); no system python, matching local dev. Pinned (not :latest) so a
# rebuild never silently picks up a new uv; bump it deliberately.
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Layer 1: resolve + install dependencies from the lockfile, cached unless the
# manifest changes. --no-install-project skips building our own package here.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Layer 2: build and install the project itself.
COPY src ./src
RUN uv sync --frozen --no-dev

# Run as a non-root user; expose the venv entry points directly so the runtime
# never needs the uv cache or network. The venv + src are read-only at runtime
# (every user-facing byte lives in Postgres), so they can stay root-owned; only
# the app user and a small scratch dir need a fast, non-recursive chown (a
# recursive chown over .venv is the build bottleneck — thousands of files).
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/.scratch && chown appuser:appuser /app/.scratch
USER appuser

EXPOSE 8000

CMD ["garmin-server", "--host", "0.0.0.0", "--port", "8000"]
