"""
app.py
======
FastAPI service for the TV / electricity-appliance demand forecaster.

Endpoints
---------
  GET  /health              → liveness check
  POST /predict             → N-month-ahead forecast (JSON)
  POST /train               → retrain the model (admin)
  GET  /api/history          → historical demand data
  GET  /api/metrics          → latest model evaluation metrics
  GET  /api/summary          → dashboard summary KPIs
  GET  /api/assistant        → deterministic Q&A over forecast data
  GET  /                    → SPA frontend

Deployed on GCP Cloud Run; scheduled via Cloud Scheduler (1st of each month).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(
    title="TV / Appliance Demand Forecast API",
    version="1.0.0",
    description="Monthly Prophet-based TV / electricity-appliance demand forecasting service",
)

logger = logging.getLogger("forecast_api")
logging.basicConfig(level=logging.INFO)

MODEL_PATH = os.getenv("MODEL_PATH", "models/prophet_appliance.pkl")
DATA_PATH = os.getenv("DATA_PATH", "data/appliance_demand.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "models")

# Mount static assets
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Schemas ──────────────────────────────────────────────────────────

class ForecastRequest(BaseModel):
    horizon: int = Field(default=8, ge=1, le=24, description="Months ahead to forecast")


class ForecastPoint(BaseModel):
    ds: str
    yhat: int
    yhat_lower: int
    yhat_upper: int


class ForecastResponse(BaseModel):
    status: str = "ok"
    horizon_months: int
    forecasts: list[ForecastPoint]


class TrainResponse(BaseModel):
    status: str
    metrics: dict


class HealthResponse(BaseModel):
    status: str = "healthy"
    model_loaded: bool


# ── Helpers ──────────────────────────────────────────────────────────

def _load_history() -> pd.DataFrame:
    """Load the historical CSV, return empty frame on error."""
    try:
        return pd.read_csv(DATA_PATH, parse_dates=["ds"])
    except Exception:
        return pd.DataFrame()


def _load_metrics() -> dict:
    """Load metrics.json, return empty dict on error."""
    metrics_path = Path(MODEL_DIR) / "metrics.json"
    try:
        return json.loads(metrics_path.read_text())
    except Exception:
        return {}


# ── Core Endpoints ───────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    model_exists = Path(MODEL_PATH).is_file()
    return HealthResponse(model_loaded=model_exists)


@app.post("/predict", response_model=ForecastResponse)
def forecast(req: ForecastRequest = ForecastRequest()):
    from src.predict import predict  # lazy import

    if not Path(MODEL_PATH).is_file():
        raise HTTPException(status_code=503, detail="Model not trained yet. POST /train first.")

    try:
        df = predict(model_path=MODEL_PATH, data_path=DATA_PATH, horizon=req.horizon)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc))

    points = [
        ForecastPoint(
            ds=row.ds.strftime("%Y-%m-%d"),
            yhat=row.yhat,
            yhat_lower=row.yhat_lower,
            yhat_upper=row.yhat_upper,
        )
        for row in df.itertuples()
    ]
    return ForecastResponse(horizon_months=req.horizon, forecasts=points)


@app.post("/train", response_model=TrainResponse)
def retrain():
    from src.train import train_and_evaluate  # lazy

    try:
        metrics = train_and_evaluate(data_path=DATA_PATH, model_dir=MODEL_DIR)
    except Exception as exc:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(exc))

    status = "passed" if metrics.get("quality_gate_passed") else "failed_quality_gate"
    return TrainResponse(status=status, metrics=metrics)


# ── Frontend API Endpoints ───────────────────────────────────────────

@app.get("/api/history")
def api_history(
    limit: int = Query(default=0, ge=0, description="Last N rows; 0=all"),
    columns: Optional[str] = Query(default=None, description="Comma-sep column names"),
):
    """Return historical demand data as JSON array."""
    df = _load_history()
    if df.empty:
        return []
    if columns:
        cols = [c.strip() for c in columns.split(",") if c.strip() in df.columns]
        if cols:
            df = df[["ds"] + [c for c in cols if c != "ds"]]
    if limit > 0:
        df = df.tail(limit)
    df["ds"] = df["ds"].dt.strftime("%Y-%m-%d")
    return df.to_dict(orient="records")


@app.get("/api/metrics")
def api_metrics():
    """Return latest model metrics from metrics.json."""
    m = _load_metrics()
    if not m:
        raise HTTPException(status_code=404, detail="No metrics found. Train the model first.")
    return m


@app.get("/api/summary")
def api_summary():
    """Dashboard summary: KPIs computed from historical data + latest metrics."""
    df = _load_history()
    m = _load_metrics()
    model_loaded = Path(MODEL_PATH).is_file()

    if df.empty:
        return {"error": "No historical data available."}

    tail = df.tail(12)  # last year
    recent = df.tail(3)  # last quarter

    summary = {
        "model_loaded": model_loaded,
        "total_months": len(df),
        "date_range": {
            "start": df["ds"].min().strftime("%Y-%m-%d"),
            "end": df["ds"].max().strftime("%Y-%m-%d"),
        },
        "latest_month": {
            "ds": df.iloc[-1]["ds"].strftime("%Y-%m-%d"),
            "units_sold": int(df.iloc[-1]["units_sold"]),
            "avg_price": round(float(df.iloc[-1]["avg_unit_price_usd"]), 2),
            "consumer_confidence": round(float(df.iloc[-1]["consumer_confidence"]), 1),
            "interest_rate": round(float(df.iloc[-1]["interest_rate_pct"]), 2),
        },
        "yearly_stats": {
            "avg_monthly_units": int(tail["units_sold"].mean()),
            "max_monthly_units": int(tail["units_sold"].max()),
            "min_monthly_units": int(tail["units_sold"].min()),
            "std_monthly_units": int(tail["units_sold"].std()),
            "total_units": int(tail["units_sold"].sum()),
        },
        "recent_trend": {
            "avg_units_3m": int(recent["units_sold"].mean()),
            "avg_price_3m": round(float(recent["avg_unit_price_usd"].mean()), 2),
            "avg_cci_3m": round(float(recent["consumer_confidence"].mean()), 1),
            "avg_rate_3m": round(float(recent["interest_rate_pct"].mean()), 2),
            "promo_months_3m": int(recent["is_promo_month"].sum()),
        },
        "metrics": m if m else None,
    }
    return summary


@app.get("/api/assistant")
def api_assistant(q: str = Query(..., min_length=1, description="User question")):
    """
    Deterministic Q&A over forecast & historical data.
    Routes questions to pre-built handlers — no LLM, no AI math.
    """
    df = _load_history()
    m = _load_metrics()
    q_lower = q.lower().strip()

    if df.empty:
        return {"answer": "No historical data is loaded. Please generate the dataset first.", "data": None}

    # ── Route: forecast / prediction questions ───────────────────────
    if any(w in q_lower for w in ["forecast", "predict", "next month", "ahead", "future", "upcoming"]):
        if not Path(MODEL_PATH).is_file():
            return {"answer": "Model is not trained yet. Please train the model first via the Training page.", "data": None}
        from src.predict import predict
        try:
            result = predict(model_path=MODEL_PATH, data_path=DATA_PATH, horizon=8)
            rows = []
            for r in result.itertuples():
                rows.append({"ds": r.ds.strftime("%Y-%m-%d"), "yhat": r.yhat, "yhat_lower": r.yhat_lower, "yhat_upper": r.yhat_upper})
            total = sum(r["yhat"] for r in rows)
            answer = f"The 8-month forecast totals **{total:,} units**.\n\n"
            answer += "| Month | Forecast | Lower 95% | Upper 95% |\n|-------|----------|-----------|----------|\n"
            for r in rows:
                answer += f"| {r['ds']} | {r['yhat']:,} | {r['yhat_lower']:,} | {r['yhat_upper']:,} |\n"
            return {"answer": answer, "data": rows}
        except Exception as e:
            return {"answer": f"Prediction failed: {e}", "data": None}

    # ── Route: model performance / accuracy / metrics ────────────────
    if any(w in q_lower for w in ["metric", "performance", "accuracy", "mape", "rmse", "mae", "r2", "r²", "quality"]):
        if not m:
            return {"answer": "No metrics available. Train the model first.", "data": None}
        gate = "PASSED" if m.get("quality_gate_passed") else "FAILED"
        answer = (
            f"**Model Performance (Hold-out Evaluation)**\n\n"
            f"| Metric | Value | Threshold | Status |\n"
            f"|--------|-------|-----------|--------|\n"
            f"| MAPE | {m.get('mape', 0):.2%} | ≤ 12% | {'Pass' if m.get('mape', 1) <= 0.12 else 'Fail'} |\n"
            f"| RMSE | {m.get('rmse', 0):,.1f} | ≤ 1,500 | {'Pass' if m.get('rmse', 9999) <= 1500 else 'Fail'} |\n"
            f"| MAE | {m.get('mae', 0):,.1f} | ≤ 1,200 | {'Pass' if m.get('mae', 9999) <= 1200 else 'Fail'} |\n"
            f"| R² | {m.get('r2', 0):.4f} | ≥ 0.82 | {'Pass' if m.get('r2', 0) >= 0.82 else 'Fail'} |\n\n"
            f"**Quality Gate: {gate}**"
        )
        return {"answer": answer, "data": m}

    # ── Route: historical stats / average / max / trend ──────────────
    if any(w in q_lower for w in ["average", "mean", "total", "sum", "max", "min", "high", "low", "trend", "history", "historical", "demand"]):
        tail = df.tail(12)
        avg = int(tail["units_sold"].mean())
        total = int(tail["units_sold"].sum())
        mx = int(tail["units_sold"].max())
        mn = int(tail["units_sold"].min())
        mx_date = tail.loc[tail["units_sold"].idxmax(), "ds"].strftime("%Y-%m-%d")
        mn_date = tail.loc[tail["units_sold"].idxmin(), "ds"].strftime("%Y-%m-%d")
        answer = (
            f"**Last 12-Month Summary**\n\n"
            f"- **Average monthly units**: {avg:,}\n"
            f"- **Total units sold**: {total:,}\n"
            f"- **Peak month**: {mx:,} units ({mx_date})\n"
            f"- **Lowest month**: {mn:,} units ({mn_date})\n"
        )
        return {"answer": answer, "data": {"avg": avg, "total": total, "max": mx, "min": mn}}

    # ── Route: price / cost ──────────────────────────────────────────
    if any(w in q_lower for w in ["price", "cost", "expensive", "cheap", "unit price"]):
        avg_price = round(float(df["avg_unit_price_usd"].mean()), 2)
        recent_price = round(float(df.tail(3)["avg_unit_price_usd"].mean()), 2)
        answer = (
            f"**Pricing Summary**\n\n"
            f"- **All-time average price**: ${avg_price}\n"
            f"- **Recent 3-month average**: ${recent_price}\n"
            f"- Price elasticity: ~−35 units per $1 increase above $390\n"
        )
        return {"answer": answer, "data": {"avg_price": avg_price, "recent_price": recent_price}}

    # ── Route: electricity / energy ──────────────────────────────────
    if any(w in q_lower for w in ["electric", "energy", "rate", "utility", "power"]):
        avg_rate = round(float(df.tail(3)["avg_electricity_rate"].mean()), 2)
        answer = (
            f"**Electricity Rate Impact (3-month avg)**\n\n"
            f"- **Average rate**: {avg_rate}¢/kWh\n"
            f"- Demand impact: −120 units per 1¢/kWh above 14¢\n"
        )
        return {"answer": answer, "data": {"avg_rate": avg_rate}}

    # ── Route: interest rate / economy ───────────────────────────────
    if any(w in q_lower for w in ["interest", "fed", "economy", "confidence", "cci", "housing"]):
        recent = df.tail(3)
        avg_ir = round(float(recent["interest_rate_pct"].mean()), 2)
        avg_cci = round(float(recent["consumer_confidence"].mean()), 1)
        avg_hs = round(float(recent["housing_starts_k"].mean()), 0)
        answer = (
            f"**Economic Indicators (3-month avg)**\n\n"
            f"- **Interest rate**: {avg_ir}%\n"
            f"- **Consumer confidence**: {avg_cci}\n"
            f"- **Housing starts**: {avg_hs:,.0f}k\n"
            f"- Rate impact: −300 units per 1% above 2.5%\n"
            f"- CCI impact: +45 units per point above 100\n"
        )
        return {"answer": answer, "data": {"interest_rate": avg_ir, "cci": avg_cci, "housing_starts": avg_hs}}

    # ── Route: promo / promotion ─────────────────────────────────────
    if any(w in q_lower for w in ["promo", "promotion", "campaign", "black friday", "prime day", "sale"]):
        promo_months = int(df["is_promo_month"].sum())
        total_months = len(df)
        pct = round(promo_months / total_months * 100, 1)
        answer = (
            f"**Promotion Summary**\n\n"
            f"- **Promo months**: {promo_months} out of {total_months} ({pct}%)\n"
            f"- Promo boost: ~+2,200 units per promotional month\n"
            f"- Key promo months: Jan (clearance), May (Memorial Day), Jul (Prime Day), Sep (Labor Day), Nov (Black Friday)\n"
        )
        return {"answer": answer, "data": {"promo_months": promo_months, "total_months": total_months}}

    # ── Fallback ─────────────────────────────────────────────────────
    return {
        "answer": (
            "I can help with these topics:\n\n"
            "- **Forecasts**: \"What is the forecast for next month?\"\n"
            "- **Model performance**: \"How accurate is the model?\"\n"
            "- **Historical trends**: \"What was the average demand last year?\"\n"
            "- **Pricing**: \"What is the average unit price?\"\n"
            "- **Electricity rates**: \"How do electricity rates affect demand?\"\n"
            "- **Economy**: \"What is the current interest rate?\"\n"
            "- **Promotions**: \"How many promo months were there?\"\n"
        ),
        "data": None,
    }


# ── SPA Frontend ─────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_spa():
    """Serve the single-page application."""
    index_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    if not index_path.is_file():
        return HTMLResponse("<h1>Frontend not built. See /docs for API reference.</h1>", status_code=200)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
