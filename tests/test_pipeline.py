"""
test_pipeline.py
=================
Comprehensive test suite for the TV / electricity-appliance demand forecast
pipeline.  Covers data generation, feature engineering, training, prediction,
and API endpoints.

Run
---
    pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Paths ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "appliance_demand.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "prophet_appliance.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


# ═══════════════════════════════════════════════════════════════
#  1.  DATASET GENERATION
# ═══════════════════════════════════════════════════════════════

class TestDataGeneration:
    """Validate synthetic dataset properties."""

    @pytest.fixture(autouse=True)
    def _load(self):
        from src.generate_dataset import generate

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.csv"
            self.df = generate(out_path=out)

    def test_row_count(self):
        """9 years × 12 months = 108 rows."""
        assert len(self.df) == 108

    def test_required_columns(self):
        expected = {
            "ds", "units_sold", "avg_electricity_rate", "consumer_confidence",
            "housing_starts_k", "avg_unit_price_usd", "is_promo_month",
            "interest_rate_pct",
        }
        assert expected.issubset(set(self.df.columns))

    def test_no_nulls(self):
        assert self.df.isnull().sum().sum() == 0

    def test_date_range(self):
        dates = pd.to_datetime(self.df["ds"])
        assert dates.min().year == 2017
        assert dates.max().year == 2025

    def test_monthly_frequency(self):
        dates = pd.to_datetime(self.df["ds"])
        diffs = dates.diff().dropna()
        assert all(d.days >= 28 and d.days <= 31 for d in diffs)

    def test_positive_units(self):
        assert (self.df["units_sold"] > 0).all()

    def test_promo_flag_binary(self):
        assert set(self.df["is_promo_month"].unique()).issubset({0, 1})

    def test_price_range(self):
        assert (self.df["avg_unit_price_usd"] >= 280).all()
        assert (self.df["avg_unit_price_usd"] <= 520).all()

    def test_electricity_rate_range(self):
        assert (self.df["avg_electricity_rate"] >= 9).all()
        assert (self.df["avg_electricity_rate"] <= 20).all()

    def test_interest_rate_range(self):
        assert (self.df["interest_rate_pct"] >= 0).all()
        assert (self.df["interest_rate_pct"] <= 6).all()

    def test_consumer_confidence_range(self):
        assert (self.df["consumer_confidence"] >= 50).all()
        assert (self.df["consumer_confidence"] <= 135).all()


# ═══════════════════════════════════════════════════════════════
#  2.  FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════

class TestFeatures:
    """Validate feature engineering functions."""

    def test_cyclic_month_columns(self):
        from src.features import add_cyclic_month

        df = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=12, freq="MS")})
        result = add_cyclic_month(df)
        assert "month_sin" in result.columns
        assert "month_cos" in result.columns

    def test_cyclic_month_range(self):
        from src.features import add_cyclic_month

        df = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=60, freq="MS")})
        result = add_cyclic_month(df)
        assert result["month_sin"].between(-1, 1).all()
        assert result["month_cos"].between(-1, 1).all()

    def test_regressor_list(self):
        from src.features import REGRESSORS

        assert len(REGRESSORS) == 8
        assert "avg_electricity_rate" in REGRESSORS
        assert "consumer_confidence" in REGRESSORS
        assert "interest_rate_pct" in REGRESSORS
        assert "month_sin" in REGRESSORS
        assert "month_cos" in REGRESSORS

    def test_configure_prophet(self):
        from src.features import configure_prophet

        m = configure_prophet()
        # Check regressors are registered
        assert len(m.extra_regressors) == 8

    def test_build_future_features(self):
        from src.features import add_cyclic_month, build_future_features

        df = pd.DataFrame({
            "ds": pd.date_range("2024-01-01", periods=12, freq="MS"),
            "units_sold": range(12),
            "avg_electricity_rate": [14.0] * 12,
            "consumer_confidence": [100.0] * 12,
            "housing_starts_k": [1300.0] * 12,
            "avg_unit_price_usd": [390.0] * 12,
            "is_promo_month": [0] * 12,
            "interest_rate_pct": [2.5] * 12,
        })
        df = add_cyclic_month(df)
        future = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=20, freq="MS")})
        result = build_future_features(df, future)
        assert len(result) == 20
        assert result.isnull().sum().sum() == 0


# ═══════════════════════════════════════════════════════════════
#  3.  TRAINING & METRICS
# ═══════════════════════════════════════════════════════════════

class TestTraining:
    """Training / metrics tests (require the dataset to exist)."""

    @pytest.fixture(autouse=True)
    def _check_data(self):
        if not DATA_PATH.is_file():
            pytest.skip("Dataset not generated yet")

    def test_metrics_file_exists(self):
        if not METRICS_PATH.is_file():
            pytest.skip("Model not trained yet")
        metrics = json.loads(METRICS_PATH.read_text())
        assert "mape" in metrics
        assert "rmse" in metrics
        assert "mae" in metrics
        assert "r2" in metrics

    def test_quality_gate_thresholds(self):
        if not METRICS_PATH.is_file():
            pytest.skip("Model not trained yet")
        m = json.loads(METRICS_PATH.read_text())
        assert m["mape"] <= 0.12, f"MAPE {m['mape']} exceeds 12%"
        assert m["rmse"] <= 1500, f"RMSE {m['rmse']} exceeds 1500"
        assert m["mae"] <= 1200, f"MAE {m['mae']} exceeds 1200"
        assert m["r2"] >= 0.82, f"R² {m['r2']} below 0.82"

    def test_model_file_exists(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Model not trained yet")
        assert MODEL_PATH.stat().st_size > 1000


# ═══════════════════════════════════════════════════════════════
#  4.  PREDICTION
# ═══════════════════════════════════════════════════════════════

class TestPrediction:
    """Prediction tests (require trained model)."""

    @pytest.fixture(autouse=True)
    def _check_model(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Model not trained yet")

    def test_predict_default_horizon(self):
        from src.predict import predict

        result = predict(model_path=str(MODEL_PATH), data_path=str(DATA_PATH))
        assert len(result) == 8
        assert set(result.columns) >= {"ds", "yhat", "yhat_lower", "yhat_upper"}

    def test_predict_custom_horizon(self):
        from src.predict import predict

        result = predict(model_path=str(MODEL_PATH), data_path=str(DATA_PATH), horizon=3)
        assert len(result) == 3

    def test_predict_positive_values(self):
        from src.predict import predict

        result = predict(model_path=str(MODEL_PATH), data_path=str(DATA_PATH), horizon=8)
        assert (result["yhat"] > 0).all()

    def test_confidence_interval_order(self):
        from src.predict import predict

        result = predict(model_path=str(MODEL_PATH), data_path=str(DATA_PATH), horizon=8)
        assert (result["yhat_lower"] <= result["yhat"]).all()
        assert (result["yhat"] <= result["yhat_upper"]).all()

    def test_predict_future_dates(self):
        from src.predict import predict

        df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
        last_date = df["ds"].max()
        result = predict(model_path=str(MODEL_PATH), data_path=str(DATA_PATH), horizon=4)
        assert (result["ds"] > last_date).all()


# ═══════════════════════════════════════════════════════════════
#  5.  API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

class TestAPI:
    """FastAPI endpoint tests."""

    @pytest.fixture(autouse=True)
    def _client(self):
        from fastapi.testclient import TestClient
        from src.app import app

        self.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert "status" in body
        assert "model_loaded" in body

    def test_api_history(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data file")
        r = self.client.get("/api/history?limit=5")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert len(data) <= 5

    def test_api_history_columns(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data file")
        r = self.client.get("/api/history?limit=3&columns=units_sold,avg_unit_price_usd")
        assert r.status_code == 200
        data = r.json()
        if data:
            assert "units_sold" in data[0]
            assert "avg_unit_price_usd" in data[0]

    def test_api_summary(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data file")
        r = self.client.get("/api/summary")
        assert r.status_code == 200
        body = r.json()
        assert "total_months" in body
        assert "latest_month" in body

    def test_api_metrics(self):
        if not METRICS_PATH.is_file():
            pytest.skip("No metrics file")
        r = self.client.get("/api/metrics")
        assert r.status_code == 200
        body = r.json()
        assert "mape" in body

    def test_predict_endpoint(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Model not trained")
        r = self.client.post("/predict", json={"horizon": 3})
        assert r.status_code == 200
        body = r.json()
        assert body["horizon_months"] == 3
        assert len(body["forecasts"]) == 3

    def test_predict_default_horizon(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Model not trained")
        r = self.client.post("/predict", json={})
        assert r.status_code == 200
        body = r.json()
        assert body["horizon_months"] == 8

    def test_api_assistant_forecast(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Model not trained")
        r = self.client.get("/api/assistant?q=What+is+the+forecast")
        assert r.status_code == 200
        body = r.json()
        assert "answer" in body

    def test_api_assistant_metrics(self):
        if not METRICS_PATH.is_file():
            pytest.skip("No metrics")
        r = self.client.get("/api/assistant?q=How+accurate+is+the+model")
        assert r.status_code == 200

    def test_api_assistant_history(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data")
        r = self.client.get("/api/assistant?q=What+was+the+average+demand")
        assert r.status_code == 200

    def test_api_assistant_price(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data")
        r = self.client.get("/api/assistant?q=What+is+the+average+price")
        assert r.status_code == 200

    def test_api_assistant_electricity(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data")
        r = self.client.get("/api/assistant?q=How+do+electricity+rates+affect+demand")
        assert r.status_code == 200

    def test_api_assistant_economy(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data")
        r = self.client.get("/api/assistant?q=What+is+the+interest+rate")
        assert r.status_code == 200

    def test_api_assistant_promo(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data")
        r = self.client.get("/api/assistant?q=How+many+promo+months")
        assert r.status_code == 200

    def test_api_assistant_fallback(self):
        if not DATA_PATH.is_file():
            pytest.skip("No data")
        r = self.client.get("/api/assistant?q=random+unknown+question")
        assert r.status_code == 200
        body = r.json()
        assert "I can help" in body["answer"]

    def test_spa_serves(self):
        r = self.client.get("/")
        assert r.status_code == 200
        assert "Appliance Forecast" in r.text
