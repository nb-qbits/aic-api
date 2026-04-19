FROM python:3.11-slim

# System deps: git + git-lfs (required for AIC silicon database)
RUN apt-get update && \
    apt-get install -y --no-install-recommends git git-lfs && \
    git lfs install && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone aiconfigurator + pull LFS data files (silicon perf database)
# GITHUB_TOKEN is passed as a build secret so LFS pull works on Render
ARG GITHUB_TOKEN
RUN git clone --depth 1 https://github.com/ai-dynamo/aiconfigurator.git /aic && \
    cd /aic && \
    git lfs pull

# Install aiconfigurator from source (includes all SDK deps)
RUN pip install --no-cache-dir /aic

# Install FastAPI server deps
RUN pip install --no-cache-dir "fastapi>=0.111" "uvicorn[standard]>=0.29" "pydantic>=2.0"

# Copy API server
COPY main.py .

EXPOSE 8000

# Workers=1 — AIC sweep is CPU-bound per request, parallelism via Render scaling
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
