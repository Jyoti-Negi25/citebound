# Two stages: the build stage carries the toolchain, the runtime stage does not.
# It keeps the shipped image smaller and, more usefully, means a compiler is not
# sitting in the container that faces the network.
FROM python:3.12-slim AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependency metadata first, so a source-only change does not invalidate the
# layer that installs several hundred megabytes of wheels.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]"


FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home --uid 10001 citebound
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY --chown=citebound:citebound migrations ./migrations
COPY --chown=citebound:citebound alembic.ini ./alembic.ini

# The image runs as a non-root user, so the default SQLite file cannot live in
# /app: that directory is root-owned and the process could not create it. A
# declared, writable data directory also makes it obvious that the SQLite
# fallback keeps state, and where. Compose overrides the URL to Postgres.
RUN install -d -o citebound -g citebound /data
ENV CITEBOUND_DATABASE_URL=sqlite+aiosqlite:////data/citebound.db
VOLUME ["/data"]

USER citebound
EXPOSE 8000

# Liveness, not readiness: this endpoint touches nothing external, so a database
# blip drains traffic through /readyz instead of restarting the container.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "citebound.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
