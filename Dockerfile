# ─────────────────────────────────────────────────────────────────────────────
# AeroMind — Application Container
#
# What this does:
#   1. Starts from a slim Python 3.11 base (no bloat)
#   2. Installs system dependencies needed by ChromaDB and sentence-transformers
#   3. Installs all Python dependencies (cached as a separate layer so
#      rebuilds are fast when you only change your code)
#   4. Copies your code in
#   5. Starts the FastAPI server on port 8000
#
# This container does NOT include Ollama — Ollama runs in its own container
# (see docker-compose.yml). AeroMind talks to it over the Docker network.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────────────────────
# build-essential: needed to compile some Python C extensions (chromadb, numpy)
# curl: used in the healthcheck
# git: sentence-transformers downloads model weights from HuggingFace Hub
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies (own layer — cached unless requirements change)
# Copying requirements first means Docker reuses this layer on code-only changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────────────────────
# .dockerignore keeps this clean (venv, __pycache__, data, logs excluded)
COPY . .

# ── Create data and log directories ──────────────────────────────────────────
# These are mounted as volumes in docker-compose so data persists across
# container restarts. Creating them here ensures they exist if no volume is mounted.
RUN mkdir -p data/vector_db logs

# ── Environment defaults ──────────────────────────────────────────────────────
# OLLAMA_HOST tells the ollama Python SDK where to find the model server.
# In docker-compose this is overridden to http://ollama:11434
# For local dev without Docker it falls back to http://localhost:11434
ENV OLLAMA_HOST=http://ollama:11434
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ── Port ──────────────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Healthcheck ───────────────────────────────────────────────────────────────
# Docker will mark the container unhealthy if /health stops responding.
# This prevents traffic being routed to a container that's still starting up.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Start command ─────────────────────────────────────────────────────────────
# Runs the FastAPI server. Workers=1 keeps it simple for a single-GPU VM.
# Increase workers if you're running on a multi-core machine without GPU
# (each worker is a separate Python process sharing no in-memory state).
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
