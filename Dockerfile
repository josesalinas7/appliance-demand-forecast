# ───────────────────────────────────────────────────────────────
#  Dockerfile — TV / Appliance Demand Forecast Service
# ───────────────────────────────────────────────────────────────
#  Multi-stage: install deps → generate data → train model → serve
#  Final image includes a pre-trained model for instant cold starts.
# ───────────────────────────────────────────────────────────────

FROM python:3.11-slim AS base

WORKDIR /app

# System deps for Prophet (PyStan/cmdstan)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate dataset & pre-train model at build time
RUN python -m src.generate_dataset && \
    python -m src.train

EXPOSE 8080

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8080"]
