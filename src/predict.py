"""
predict.py
==========
Load a trained Prophet model and produce an N-month-ahead forecast
for TV / electricity-appliance demand.

Returns a DataFrame with columns:
    ds, yhat, yhat_lower, yhat_upper

Usage
-----
    from src.predict import predict
    df = predict(horizon=8)           # 8-month ahead forecast
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.features import build_future_features


def predict(
    model_path: str | Path = "models/prophet_appliance.pkl",
    data_path: str | Path = "data/appliance_demand.csv",
    horizon: int = 8,
) -> pd.DataFrame:
    """
    Generate an ``horizon``-month forecast using a persisted Prophet model.

    Parameters
    ----------
    model_path : path to the .pkl model file
    data_path  : path to the historical CSV (for regressor imputation)
    horizon    : number of months ahead to predict (1–24)

    Returns
    -------
    pd.DataFrame  with columns  ds, yhat, yhat_lower, yhat_upper
    """
    m = joblib.load(model_path)
    df = pd.read_csv(data_path, parse_dates=["ds"])

    future = m.make_future_dataframe(periods=horizon, freq="MS")
    future = build_future_features(df, future)

    forecast = m.predict(future)
    result = forecast.tail(horizon)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()

    # Round to whole units (integer demand)
    for col in ("yhat", "yhat_lower", "yhat_upper"):
        result[col] = result[col].round(0).astype(int)

    return result.reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--model", default="models/prophet_appliance.pkl")
    parser.add_argument("--data", default="data/appliance_demand.csv")
    args = parser.parse_args()

    out = predict(model_path=args.model, data_path=args.data, horizon=args.horizon)
    print(out.to_string(index=False))
