"""
generate_dataset.py
====================
Synthesise a realistic *monthly* TV / electricity-appliance demand dataset.

Grain  : one row per calendar month (first day of month)
Span   : 2017-01 → 2025-12  (108 months / 9 years)
Target : units_sold — monthly unit shipments of consumer electronics / appliances

Regressors (exogenous features)
-------------------------------
1.  avg_electricity_rate   — average retail electricity rate (¢ / kWh)
2.  consumer_confidence    — Conference Board CCI (index, 50-130)
3.  housing_starts_k       — new-home starts (thousands, monthly SAAR)
4.  avg_unit_price_usd     — weighted-average selling price per unit ($)
5.  is_promo_month         — 1 if major retail promo (Black Friday / Prime Day / Memorial Day / Labor Day)
6.  interest_rate_pct      — effective Federal Funds rate (%)

Seasonality is baked in via calendar month directly (Prophet yearly seasonality)
plus explicit promo / holiday flags that add demand spikes.

Usage
-----
    python -m src.generate_dataset          # writes data/appliance_demand.csv
    python -m src.generate_dataset --rows   # prints row count to stdout
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = "2017-01-01"
END = "2025-12-01"
OUT_PATH = Path("data/appliance_demand.csv")

# US promo months: Jan (post-holiday clearance), May (Memorial Day), Jul (Prime Day),
# Sep (Labor Day), Nov (Black Friday / Cyber Monday)
PROMO_MONTHS = {1, 5, 7, 9, 11}


def _seasonal_multiplier(month: int) -> float:
    """
    Return a multiplicative seasonal factor.
    Peak demand in Nov–Dec (holiday gifting), secondary peak May–Jun (summer housing),
    trough in Feb–Mar (post-holiday slump).
    """
    # cosine curve peaking at month 11 (November)
    phase = 2 * math.pi * (month - 11) / 12
    return 1.0 + 0.22 * math.cos(phase)


def generate(
    start: str = START,
    end: str = END,
    seed: int = SEED,
    out_path: str | Path = OUT_PATH,
) -> pd.DataFrame:
    """Generate the full synthetic dataset and write to CSV."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="MS")  # Month Start
    n = len(dates)

    # ── Exogenous feature generation ─────────────────────────────────
    # Electricity rate: slow upward trend + noise  (¢/kWh)
    electricity_trend = np.linspace(12.0, 16.5, n)
    avg_electricity_rate = electricity_trend + rng.normal(0, 0.4, n)
    avg_electricity_rate = np.clip(avg_electricity_rate, 9.0, 20.0).round(2)

    # Consumer confidence index: mean-reverting around 100 with drift
    cci = np.empty(n)
    cci[0] = 100.0
    for i in range(1, n):
        cci[i] = cci[i - 1] + 0.15 * (100 - cci[i - 1]) + rng.normal(0, 3.0)
        # COVID dip (Mar 2020 – Jun 2020)
        if dates[i].year == 2020 and dates[i].month in (3, 4, 5, 6):
            cci[i] -= 18
    cci = np.clip(cci, 50, 135).round(1)

    # Housing starts (thousands, SAAR) — seasonal + trend
    hs_trend = np.linspace(1200, 1450, n)
    hs_seasonal = 80 * np.sin(2 * np.pi * np.arange(n) / 12)
    housing_starts_k = hs_trend + hs_seasonal + rng.normal(0, 40, n)
    # COVID dip
    for i, d in enumerate(dates):
        if d.year == 2020 and d.month in (4, 5):
            housing_starts_k[i] -= 350
    housing_starts_k = np.clip(housing_starts_k, 600, 1800).round(0)

    # Average unit price ($) — slow deflation trend + noise
    price_trend = np.linspace(420, 365, n)
    avg_unit_price = price_trend + rng.normal(0, 12, n)
    avg_unit_price = np.clip(avg_unit_price, 280, 520).round(2)

    # Interest rate (%) — low → rise → plateau pattern (mimics 2017-2025)
    # 24 + 12 + 12 + 12 + 12 + 12 + 24 = 108
    interest_base = np.concatenate([
        np.linspace(1.0, 2.4, 24),   # 2017-2018: tightening
        np.linspace(2.4, 1.6, 12),   # 2019: easing
        np.linspace(1.6, 0.1, 12),   # 2020: COVID zero + near-zero
        np.linspace(0.1, 0.3, 12),   # 2021: still low
        np.linspace(0.3, 4.5, 12),   # 2022: aggressive hikes
        np.linspace(4.5, 5.3, 12),   # 2023: peak
        np.linspace(5.3, 4.6, 24),   # 2024-2025: gradual cuts
    ])
    interest_rate = interest_base[:n] + rng.normal(0, 0.08, n)
    interest_rate = np.clip(interest_rate, 0.0, 6.0).round(2)

    # Promo flag
    is_promo = np.array([1 if d.month in PROMO_MONTHS else 0 for d in dates])

    # ── Target: units_sold ─────────────────────────────────────────
    base_demand = 14000  # monthly baseline
    units = np.zeros(n)
    for i, d in enumerate(dates):
        seasonal = _seasonal_multiplier(d.month)
        demand = base_demand * seasonal

        # Regressor effects
        demand += (cci[i] - 100) * 45            # +45 units per CCI point above 100
        demand += (housing_starts_k[i] - 1300) * 3.5  # housing proxy
        demand -= (avg_unit_price[i] - 390) * 35  # price elasticity negative
        demand -= (interest_rate[i] - 2.5) * 300  # higher rates → less spend
        demand -= (avg_electricity_rate[i] - 14) * 120  # higher elec cost → lower demand
        demand += is_promo[i] * 2200              # promo boost

        # COVID effect
        if d.year == 2020 and d.month in (3, 4, 5):
            demand *= 0.55
        elif d.year == 2020 and d.month in (6, 7, 8, 9, 10, 11, 12):
            demand *= 1.15  # rebound / WFH electronics boom

        # Trend: slight long-term growth
        year_offset = (d.year - 2017) + d.month / 12
        demand += year_offset * 180

        # Noise
        demand += rng.normal(0, 220)
        units[i] = max(int(round(demand)), 500)

    df = pd.DataFrame({
        "ds": dates,
        "units_sold": units.astype(int),
        "avg_electricity_rate": avg_electricity_rate,
        "consumer_confidence": cci,
        "housing_starts_k": housing_starts_k,
        "avg_unit_price_usd": avg_unit_price,
        "is_promo_month": is_promo,
        "interest_rate_pct": interest_rate,
    })

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"✓ Wrote {len(df)} rows → {out}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", action="store_true", help="Print row count only")
    args = parser.parse_args()
    df = generate()
    if args.rows:
        print(len(df))
