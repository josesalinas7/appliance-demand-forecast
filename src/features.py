"""
features.py
============
Feature engineering & Prophet configuration for the monthly
TV / electricity-appliance demand model.

Regressors (all additive)
-------------------------
1.  avg_electricity_rate   — retail elec. cost (¢/kWh); higher → lower demand
2.  consumer_confidence    — CCI index; higher → more spending
3.  housing_starts_k       — new-home starts (000s); proxy for big-ticket purchases
4.  avg_unit_price_usd     — average selling price ($); price elasticity negative
5.  is_promo_month         — binary flag for major promo months
6.  interest_rate_pct      — Fed Funds rate (%); higher → consumers defer purchases
7.  month_sin              — cyclical month encoding (sin component)
8.  month_cos              — cyclical month encoding (cos component)

Holidays
--------
US public holidays affecting appliance sales:
  - New Year's Day, Presidents' Day, Memorial Day, Independence Day,
    Labor Day, Columbus Day, Veterans Day, Thanksgiving, Black Friday,
    Christmas, Prime Day (July 15–16 approximation)

Prophet Hyper-parameters
------------------------
  growth            = "linear"
  yearly_seasonality = True (Fourier order 8, 16 terms)
  weekly_seasonality = False   (monthly grain)
  daily_seasonality  = False
  changepoint_prior  = 0.03    (smooth trend for monthly data)
  seasonality_prior  = 8.0
  holidays_prior     = 12.0
  interval_width     = 0.95
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from prophet import Prophet

# ── Regressor list (order matters for UI display) ────────────────────
REGRESSORS: list[str] = [
    "avg_electricity_rate",
    "consumer_confidence",
    "housing_starts_k",
    "avg_unit_price_usd",
    "is_promo_month",
    "interest_rate_pct",
    "month_sin",
    "month_cos",
]

# ── US holidays relevant to appliance sales ──────────────────────────
_RAW_HOLIDAYS: dict[str, list[str]] = {
    "New Year's Day":   ["01-01"],
    "Presidents' Day":  ["02-19", "02-20", "02-17", "02-15"],  # approx 3rd Mon
    "Memorial Day":     ["05-28", "05-27", "05-29", "05-30", "05-25", "05-26"],
    "Independence Day": ["07-04"],
    "Prime Day":        ["07-15"],
    "Labor Day":        ["09-04", "09-03", "09-02", "09-01", "09-05", "09-06", "09-07"],
    "Columbus Day":     ["10-09", "10-08", "10-10", "10-14", "10-12", "10-13"],
    "Veterans Day":     ["11-11"],
    "Thanksgiving":     ["11-23", "11-22", "11-24", "11-25", "11-26", "11-27", "11-28"],
    "Black Friday":     ["11-24", "11-23", "11-25", "11-26", "11-27", "11-28", "11-29"],
    "Christmas":        ["12-25"],
}


def _expand_holidays(start_year: int = 2016, end_year: int = 2027) -> pd.DataFrame:
    """Build a Prophet-compatible holidays DataFrame."""
    rows: list[dict] = []
    for name, md_list in _RAW_HOLIDAYS.items():
        for year in range(start_year, end_year + 1):
            for md in md_list:
                try:
                    ds = pd.Timestamp(f"{year}-{md}")
                    rows.append({"holiday": name, "ds": ds, "lower_window": 0, "upper_window": 1})
                except ValueError:
                    continue
    return pd.DataFrame(rows).drop_duplicates(subset=["holiday", "ds"])


def add_cyclic_month(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin / cos month encoding columns in-place."""
    month = pd.to_datetime(df["ds"]).dt.month
    df["month_sin"] = np.sin(2 * math.pi * month / 12).round(6)
    df["month_cos"] = np.cos(2 * math.pi * month / 12).round(6)
    return df


def configure_prophet() -> "Prophet":
    """
    Return a fully-configured Prophet instance for monthly appliance demand.
    Must call prophet.fit(df) separately after adding regressor columns.
    """
    from prophet import Prophet

    holidays_df = _expand_holidays()

    m = Prophet(
        growth="linear",
        yearly_seasonality=8,       # Fourier order for monthly data
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=8.0,
        holidays_prior_scale=12.0,
        holidays=holidays_df,
        interval_width=0.95,
    )

    for reg in REGRESSORS:
        m.add_regressor(reg, mode="additive")

    return m


def build_future_features(
    df: pd.DataFrame,
    future: pd.DataFrame,
) -> pd.DataFrame:
    """
    Populate regressor columns in the ``future`` DataFrame.

    For months inside ``df`` → use known values.
    For months beyond ``df`` → impute with trailing-12-month median values,
    preserving seasonal promo patterns.
    """
    future = future.copy()
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    future["ds"] = pd.to_datetime(future["ds"])

    merged = future.merge(df.drop(columns=["units_sold"], errors="ignore"), on="ds", how="left")

    # Impute missing future rows with trailing 12-month medians
    tail = df.tail(12)
    defaults: dict[str, float] = {}
    for col in REGRESSORS:
        if col in ("month_sin", "month_cos"):
            continue
        if col == "is_promo_month":
            defaults[col] = 0  # filled per-month below
        elif col in tail.columns:
            defaults[col] = float(tail[col].median())
        else:
            defaults[col] = 0.0

    for col in REGRESSORS:
        if col in ("month_sin", "month_cos"):
            continue
        if col == "is_promo_month":
            merged[col] = merged[col].fillna(
                merged["ds"].dt.month.map(
                    lambda m: 1 if m in {1, 5, 7, 9, 11} else 0
                )
            )
        else:
            merged[col] = merged[col].fillna(defaults[col])

    merged = add_cyclic_month(merged)
    return merged
