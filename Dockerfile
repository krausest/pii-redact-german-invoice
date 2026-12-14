# syntax=docker/dockerfile:1

# =========================================================================== #
# Stage 1 — build the Svelte SPA
# =========================================================================== #
FROM node:24-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build            # -> /build/dist

# =========================================================================== #
# Stage 2 — Python runtime: serves the API and the built SPA on one port
#
# Build for linux/amd64: paddlepaddle ships no linux-aarch64 wheel (only
# manylinux1_x86_64 / macOS-arm64 / win). On Apple Silicon build with
# `docker build --platform linux/amd64 .` (runs under emulation).
# =========================================================================== #
FROM cgr.dev/chainguard/wolfi-base AS runtime

# The *image* is AGPL because it bundles PyMuPDF; the project source itself is
# MIT — see docs/LICENSE.md ("License of the built Docker image").
LABEL org.opencontainers.image.source=https://github.com/krausest/pii-redact-german-invoice
LABEL org.opencontainers.image.description="Removes PII from German invoices. FastAPI service with bundled web UI and REST API; all models baked in, runs fully offline."
LABEL org.opencontainers.image.licenses=AGPL-3.0-or-later

# Wolfi is a rolling glibc distro, so manylinux wheels work. mesa-gl (libGL) and
# glib are for opencv-contrib-python, which PaddleX requires by name — the headless
# build would not satisfy its dependency check. libgomp is for paddle/onnxruntime.
RUN apk upgrade --no-cache \
    && apk add --no-cache python-3.13 libstdc++ libgomp glib mesa-gl

# Non-root user up front: every build step below runs as appuser, so files are
# owned correctly when written — a final `chown -R` would duplicate /app in a layer.
RUN adduser -D -u 10001 appuser && mkdir /app && chown appuser:appuser /app
USER appuser

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=python3.13 \
    UV_PYTHON_DOWNLOADS=never \
    PADDLE_PDX_CACHE_HOME=/app/.paddle_cache \
    HF_HOME=/app/.hf_cache \
    PII_STATIC_DIR=/app/static \
    PATH=/app/.venv/bin:$PATH

# --- Dependency layer (cached across source changes) ---
# uv is mounted for the build steps only, so it does not ship in the image.
# `latest`, not a pin: an older uv cannot read a uv.lock written by a newer one.
# `--no-default-groups` drops the dev group (pytest) and the guard-omni group
# (torch): the image offers presidio only. The uv cache is a build-cache mount
# so it stays out of the image.
COPY --chown=appuser:appuser pyproject.toml uv.lock README.md ./
RUN --mount=from=ghcr.io/astral-sh/uv:latest,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/home/appuser/.cache/uv,uid=10001,gid=10001 \
    uv sync --frozen --no-default-groups --no-install-project

# --- Application source + built SPA ---
COPY --chown=appuser:appuser backend/ backend/
COPY --chown=appuser:appuser config.toml ./
COPY --chown=appuser:appuser docker/warmup.py ./
COPY --chown=appuser:appuser --from=frontend /build/dist /app/static
RUN --mount=from=ghcr.io/astral-sh/uv:latest,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/home/appuser/.cache/uv,uid=10001,gid=10001 \
    uv sync --frozen --no-default-groups

# --- Bake every model into the image (offline runtime) ---
# HF_HUB_OFFLINE=0 is set for this step only so the models may download; the ENV
# below forces offline at runtime. Populates /app/.paddle_cache and /app/.hf_cache.
RUN HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python warmup.py

EXPOSE 8000
# Offline is enforced, not assumed: warmup.py baked every model above, so any
# download attempt at runtime is a missed bake — make it fail loudly.
#
# Presidio's EmailRecognizer calls tldextract, which fetches the Public Suffix List
# without a timeout; behind a dropping firewall that hangs ~2 min per address. An
# empty URL list makes it use its bundled snapshot.
#
# Four config keys are overridable per container without rebuilding or mounting a
# config.toml: `-e PII_OCR_BACKEND=paddle|onnxruntime`, `-e PII_CLASSIFIER=presidio`, `-e PII_UNWARP=false` (skip the
# dewarping model — much faster on flat scans and PDFs, and it is what makes a
# CPU-only container usable) and `-e PII_REDACT_REGIONS=false` (the
# letterhead/footer/sender-column pass). All are left unset here so the baked
# config.toml stays the single source of the defaults; an unparseable value fails
# at startup rather than being ignored. Note PII_UNWARP only sets the *default* for
# `?unwarp=` — a request that names the parameter still wins.
ENV WEB_CONCURRENCY=1 REQUEST_TIMEOUT=120 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS=""
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]

# One worker loads the full model set (~2 GB RAM); scale with container replicas.
# `exec` makes gunicorn PID 1, so `docker stop` reaches it.
CMD exec gunicorn backend.api:app -k uvicorn.workers.UvicornWorker \
    -w ${WEB_CONCURRENCY} -b 0.0.0.0:8000 --timeout ${REQUEST_TIMEOUT}
