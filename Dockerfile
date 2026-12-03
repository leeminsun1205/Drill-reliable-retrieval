# syntax=docker/dockerfile:1
FROM node:22.16.0-bookworm-slim AS frontend
WORKDIR /web
COPY demo/web/package.json demo/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY demo/web/index.html demo/web/tsconfig.json demo/web/vite.config.ts ./
COPY demo/web/src/ ./src/
RUN npm run build

FROM python:3.12-slim-bookworm AS app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN useradd --create-home --uid 10001 drill \
    && install -d -o drill -g drill /work
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY --from=frontend /web/dist ./demo/web/dist
EXPOSE 8501
HEALTHCHECK --interval=5s --timeout=3s --retries=3 \
    CMD ["python", "-c", "import json, sys, urllib.request; sys.exit(not json.load(urllib.request.urlopen('http://127.0.0.1:8501/api/health', timeout=2))['ready'])"]

FROM app AS inference
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url "$TORCH_INDEX_URL" torch==2.11.0 \
    && python -m pip install --no-cache-dir '.[demo,dense,vietnamese,ltr]'
USER drill
CMD ["python", "-m", "uvicorn", "drill_ir.demo.api:app", "--host", "0.0.0.0", "--port", "8501", "--workers", "1"]

FROM app AS smoke
RUN python - <<'PY'
import subprocess
import sys
import tomllib

with open("pyproject.toml", "rb") as project_file:
    dependencies = tomllib.load(project_file)["project"]["optional-dependencies"]["demo"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *dependencies])
PY
ENV PYTHONPATH=/app/src
USER drill
CMD ["python", "-m", "uvicorn", "drill_ir.demo.docker_smoke:app", "--host", "0.0.0.0", "--port", "8501", "--workers", "1"]
