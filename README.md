# 📺 TV / Electricity Appliance Demand Forecast

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-00C7B7.svg)](https://fastapi.tiangolo.com)
[![Prophet](https://img.shields.io/badge/Prophet-1.1.5+-5B2C6F.svg)](https://facebook.github.io/prophet/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](Dockerfile)
[![Cloud Run](https://img.shields.io/badge/GCP-Cloud%20Run-4285F4.svg)](deploy.sh)

**Production-grade monthly demand forecasting for TV & electricity appliances** using Facebook Prophet with 8 additive regressors, quality-gated training, and a full-stack IG-style SPA dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Model Specification](#model-specification)
- [Feature Engineering](#feature-engineering)
- [Quality Gates](#quality-gates)
- [API Reference](#api-reference)
- [Frontend Dashboard](#frontend-dashboard)
- [Quick Start](#quick-start)
- [Docker](#docker)
- [GCP Cloud Run Deployment](#gcp-cloud-run-deployment)
- [Testing](#testing)
- [Project Structure](#project-structure)

---

## Overview

| Property | Value |
|----------|-------|
| **Domain** | Consumer electronics — TVs, appliances, electrical equipment |
| **Grain** | Monthly (1st of each month) |
| **Forecast horizon** | 1–24 months (default: **8 months**) |
| **Training span** | 2017-01 → 2024-06 (~90 months) |
| **Hold-out span** | 2024-07 → 2025-12 (~18 months) |
| **Algorithm** | Facebook Prophet (Bayesian additive model) |
| **Regressors** | 8 additive exogenous features |
| **Confidence interval** | 95% |
| **Serving** | FastAPI + Uvicorn on GCP Cloud Run |
| **Auto-retrain** | Cloud Scheduler — 1st of each month, 06:00 UTC |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Cloud Scheduler                          │
│               (1st of month, 06:00 UTC)                     │
│                     POST /train                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                  GCP Cloud Run                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  FastAPI (uvicorn)                                     │ │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐ │ │
│  │  │ /predict │ │  /train  │ │ /api/*   │ │  / (SPA)  │ │ │
│  │  └────┬─────┘ └────┬─────┘ └────┬─────┘ └───────────┘ │ │
│  │       │            │            │                       │ │
│  │  ┌────▼────────────▼────────────▼─────────────────────┐ │ │
│  │  │  Prophet Model (.pkl) + Historical CSV + metrics   │ │ │
│  │  └────────────────────────────────────────────────────┘ │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## Model Specification

### Algorithm

**Facebook Prophet** — a Bayesian structural time-series model that decomposes demand into:

$$\hat{y}(t) = g(t) + s(t) + h(t) + \sum_{j} \beta_j x_j(t) + \varepsilon_t$$

| Component | Description |
|-----------|-------------|
| $g(t)$ | **Linear trend** — piecewise linear with automatic changepoint detection |
| $s(t)$ | **Yearly seasonality** — Fourier series, order 8 (16 terms) |
| $h(t)$ | **Holiday effects** — 11 US retail holidays with spillover windows |
| $\beta_j x_j$ | **Regressors** — 8 additive exogenous features |
| $\varepsilon_t$ | **Residual noise** |

### Hyper-parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `growth` | `"linear"` | No market saturation cap |
| `yearly_seasonality` | Fourier order 8 | Captures monthly seasonal shape |
| `weekly_seasonality` | `False` | Monthly grain — not applicable |
| `daily_seasonality` | `False` | Monthly grain — not applicable |
| `changepoint_prior_scale` | `0.03` | Smooth trend for monthly data (less overfitting) |
| `seasonality_prior_scale` | `8.0` | Moderately flexible seasonal component |
| `holidays_prior_scale` | `12.0` | Relaxed — lets holiday effects fit freely |
| `interval_width` | `0.95` | 95% prediction intervals |

### Cross-Validation

| Setting | Value |
|---------|-------|
| Initial training window | 48 months (~4 years) |
| Expansion period | 6 months |
| Forecast horizon | 3 months |
| Strategy | Expanding window |

---

## Feature Engineering

### 8 Additive Regressors

| # | Feature | Type | Unit | Effect on Demand |
|---|---------|------|------|-----------------|
| 1 | `avg_electricity_rate` | Continuous | ¢/kWh | **Negative** — higher energy costs reduce appliance purchases (~−120 units/¢) |
| 2 | `consumer_confidence` | Continuous | Index (50–135) | **Positive** — higher CCI → more spending (~+45 units/point above 100) |
| 3 | `housing_starts_k` | Continuous | Thousands (SAAR) | **Positive** — new homes need appliances (~+3.5 units/thousand) |
| 4 | `avg_unit_price_usd` | Continuous | $ | **Negative** — price elasticity (~−35 units/$1 above $390) |
| 5 | `is_promo_month` | Binary | 0/1 | **Positive** — promotional months (Jan, May, Jul, Sep, Nov) boost demand (~+2,200 units) |
| 6 | `interest_rate_pct` | Continuous | % | **Negative** — higher rates reduce big-ticket purchases (~−300 units/1%) |
| 7 | `month_sin` | Continuous | [−1, 1] | Cyclical month encoding (sine component) |
| 8 | `month_cos` | Continuous | [−1, 1] | Cyclical month encoding (cosine component) |

### Holiday Calendar

11 US retail holidays with `upper_window=1` (day-after effect):

- New Year's Day, Presidents' Day, Memorial Day, Independence Day
- Prime Day (Jul 15), Labor Day, Columbus Day, Veterans Day
- Thanksgiving, Black Friday, Christmas

### Future Value Imputation

For months beyond the training set, regressor values are imputed using:
- **Trailing 12-month median** for continuous features
- **Calendar-based pattern** for `is_promo_month` (months 1, 5, 7, 9, 11)
- **Computed** for `month_sin` / `month_cos`

---

## Quality Gates

Every training run must pass **all four** gates to persist the model:

| Metric | Threshold | Description |
|--------|-----------|-------------|
| **MAPE** | ≤ 12% | Mean Absolute Percentage Error on hold-out |
| **RMSE** | ≤ 1,500 units | Root Mean Square Error |
| **MAE** | ≤ 1,200 units | Mean Absolute Error |
| **R²** | ≥ 0.82 | Coefficient of determination |

---

## API Reference

### `GET /health`

```json
{"status": "healthy", "model_loaded": true}
```

### `POST /predict`

**Request:**
```json
{"horizon": 8}
```

**Response:**
```json
{
  "status": "ok",
  "horizon_months": 8,
  "forecasts": [
    {"ds": "2026-01-01", "yhat": 14250, "yhat_lower": 12100, "yhat_upper": 16400},
    ...
  ]
}
```

### `POST /train`

Triggers full retraining pipeline. Returns metrics + quality gate result.

### `GET /api/history?limit=24&columns=units_sold,avg_unit_price_usd`

Returns historical data as JSON array. Optional `limit` and `columns` filters.

### `GET /api/metrics`

Returns latest `metrics.json` content.

### `GET /api/summary`

Returns dashboard KPIs: latest month stats, 12-month aggregates, recent quarter trend, model metrics.

### `GET /api/assistant?q=What+is+the+forecast`

Deterministic Q&A — routes questions to pre-built data handlers (no LLM).

### `GET /`

Serves the SPA frontend.

---

## Frontend Dashboard

6-page instant-navigation SPA with IG-style UI:

| Page | Description |
|------|-------------|
| **Dashboard** | KPI cards, 24-month demand trend with 3-month MA, recent quarter snapshot, model health badge |
| **Forecast Explorer** | Horizon slider (1–24 months), Chart.js forecast visualization with 95% CI, detail table, CSV/JSON export |
| **Model Performance** | MAPE/RMSE/MAE/R² metric cards, quality gate progress bars, actual demand chart, feature importance |
| **Data Explorer** | Time window filter, feature selector, trend chart, price-demand scatter, full data table, CSV export |
| **Training** | Retrain button with live status, post-train metrics display, full Prophet config reference |
| **Ask Assistant** | Chat UI with suggested questions, Markdown-rendered deterministic Q&A |

**Stack:** Vanilla HTML/CSS/JS, Chart.js (CDN), Marked.js (CDN), CSS custom properties, dark/light theme toggle.

---

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Install & Run

```bash
# Clone
git clone https://github.com/josesalinas7/appliance-demand-forecast.git
cd appliance-demand-forecast

# Install
pip install -r requirements.txt

# Generate synthetic dataset
python -m src.generate_dataset

# Train model
python -m src.train

# Start server
uvicorn src.app:app --host 0.0.0.0 --port 8080

# Open browser → http://localhost:8080
```

### Predict from CLI

```bash
python -m src.predict --horizon 8
```

---

## Docker

```bash
# Build (includes dataset generation + model training)
docker build -t appliance-forecast .

# Run
docker run -p 8080:8080 appliance-forecast

# Open → http://localhost:8080
```

---

## GCP Cloud Run Deployment

```bash
chmod +x deploy.sh
./deploy.sh <PROJECT_ID> <REGION>
```

This will:
1. Enable Cloud Build, Cloud Run, Cloud Scheduler APIs
2. Build container image via Cloud Build
3. Deploy to Cloud Run (2 vCPU, 2 GiB RAM)
4. Create Cloud Scheduler job (1st of each month, 06:00 UTC → `POST /train`)

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/prophet_appliance.pkl` | Path to serialized model |
| `DATA_PATH` | `data/appliance_demand.csv` | Path to historical dataset |
| `MODEL_DIR` | `models` | Directory for model + metrics |

---

## Testing

```bash
# Full suite
pytest tests/test_pipeline.py -v

# Quick (skip training-dependent tests)
pytest tests/test_pipeline.py -v -k "TestDataGeneration or TestFeatures"
```

### Test Categories

| Category | Tests | Description |
|----------|-------|-------------|
| `TestDataGeneration` | 11 | Dataset shape, columns, ranges, frequency, nulls |
| `TestFeatures` | 5 | Cyclic encoding, regressor list, Prophet config, future features |
| `TestTraining` | 3 | Metrics file, quality gates, model artifact |
| `TestPrediction` | 5 | Horizons, positive values, CI ordering, future dates |
| `TestAPI` | 16 | All endpoints including assistant routing + SPA serving |

---

## Project Structure

```
appliance-demand-forecast/
├── data/
│   └── appliance_demand.csv       # 108 rows (2017-01 → 2025-12), monthly
├── models/
│   ├── prophet_appliance.pkl      # Serialized trained model
│   └── metrics.json               # Latest evaluation metrics
├── src/
│   ├── __init__.py
│   ├── app.py                     # FastAPI service (8 endpoints + SPA)
│   ├── features.py                # 8 regressors, holiday calendar, Prophet config
│   ├── generate_dataset.py        # Synthetic data generator (seed=42)
│   ├── predict.py                 # N-month forecast from trained model
│   └── train.py                   # Full training pipeline with quality gates
├── static/
│   └── index.html                 # 6-page SPA frontend (Chart.js + Marked.js)
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py           # 40 tests across 5 categories
├── Dockerfile                     # Multi-stage build with pre-training
├── deploy.sh                      # GCP Cloud Run deployment script
├── pyproject.toml                 # Project metadata + tool config
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## License

MIT
