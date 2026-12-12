# 1) Build the React app
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 2) Python server. Slow steps first so code changes reuse the cache.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /app

# Models (3.6 GB): rebuilt only when deploy/download_models.py changes
RUN pip install "huggingface_hub[hf_xet]>=1.3,<2"
COPY deploy/download_models.py deploy/
RUN python deploy/download_models.py

# Libraries: rebuilt only when requirements-server.txt changes
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-server.txt ./
RUN pip install -r requirements-server.txt

# Code and frontend: rebuilt on every change (seconds)
COPY embedding/sparse.py embedding/
COPY preprocessing/citations.py preprocessing/terms.py preprocessing/usc_ina_table.py preprocessing/
COPY retrieval/ retrieval/
COPY api/ api/
COPY --from=web /web/dist frontend/dist

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LAW_POOL=15 CASE_POOL=10 PORT=8000
EXPOSE 8000
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips="*"
