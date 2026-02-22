#!/usr/bin/env bash
# ───────────────────────────────────────────────────────────────
#  deploy.sh — Build & deploy to GCP Cloud Run
# ───────────────────────────────────────────────────────────────
#  Usage:
#    chmod +x deploy.sh
#    ./deploy.sh                         # defaults
#    ./deploy.sh my-project us-central1  # custom project & region
# ───────────────────────────────────────────────────────────────

set -euo pipefail

# ── Configuration ────────────────────────────────────────────
PROJECT_ID="${1:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${2:-us-central1}"
SERVICE_NAME="appliance-forecast"
IMAGE="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"
MEMORY="2Gi"
CPU="2"
TIMEOUT="900"
MIN_INSTANCES=0
MAX_INSTANCES=5

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  TV / Appliance Demand Forecast — Cloud Run Deployment  ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  Project : ${PROJECT_ID}"
echo "║  Region  : ${REGION}"
echo "║  Service : ${SERVICE_NAME}"
echo "║  Image   : ${IMAGE}"
echo "╚══════════════════════════════════════════════════════════╝"

# ── 1. Enable required APIs ──────────────────────────────────
echo "→ Enabling APIs..."
gcloud services enable \
    cloudbuild.googleapis.com \
    run.googleapis.com \
    cloudscheduler.googleapis.com \
    --project="${PROJECT_ID}" --quiet

# ── 2. Build container image ─────────────────────────────────
echo "→ Building container image..."
gcloud builds submit \
    --tag "${IMAGE}" \
    --project="${PROJECT_ID}" \
    --timeout="${TIMEOUT}" \
    --quiet

# ── 3. Deploy to Cloud Run ──────────────────────────────────
echo "→ Deploying to Cloud Run..."
gcloud run deploy "${SERVICE_NAME}" \
    --image "${IMAGE}" \
    --region "${REGION}" \
    --project "${PROJECT_ID}" \
    --platform managed \
    --allow-unauthenticated \
    --memory "${MEMORY}" \
    --cpu "${CPU}" \
    --min-instances "${MIN_INSTANCES}" \
    --max-instances "${MAX_INSTANCES}" \
    --timeout "${TIMEOUT}" \
    --set-env-vars "MODEL_PATH=models/prophet_appliance.pkl,DATA_PATH=data/appliance_demand.csv,MODEL_DIR=models" \
    --quiet

SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
    --region "${REGION}" \
    --project "${PROJECT_ID}" \
    --format "value(status.url)")

echo ""
echo "✅ Deployed successfully!"
echo "   URL: ${SERVICE_URL}"
echo ""

# ── 4. Set up Cloud Scheduler (1st of each month, 06:00 UTC) ─
echo "→ Creating monthly retrain schedule..."
gcloud scheduler jobs delete "${SERVICE_NAME}-retrain" \
    --location="${REGION}" \
    --project="${PROJECT_ID}" \
    --quiet 2>/dev/null || true

gcloud scheduler jobs create http "${SERVICE_NAME}-retrain" \
    --location="${REGION}" \
    --project="${PROJECT_ID}" \
    --schedule="0 6 1 * *" \
    --uri="${SERVICE_URL}/train" \
    --http-method=POST \
    --attempt-deadline="${TIMEOUT}s" \
    --quiet

echo "✅ Scheduler configured: 1st of each month at 06:00 UTC"
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  Health check : curl ${SERVICE_URL}/health"
echo "  API docs     : ${SERVICE_URL}/docs"
echo "  Frontend     : ${SERVICE_URL}/"
echo "═══════════════════════════════════════════════════════════"
