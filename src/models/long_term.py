from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOCAL_TZ, ZONES


def build_long_term_demo(prices: pd.DataFrame) -> pd.DataFrame:
    work = prices.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    local = work["timestamp_utc"].dt.tz_convert(LOCAL_TZ)
    work["month"] = local.dt.month
    work["hour_local"] = local.dt.hour
    profiles = work.groupby(["zone", "month", "hour_local"])["price_eur_mwh"].agg(["median", "std"]).reset_index()
    timestamps = pd.date_range("2026-06-01T00:00:00Z", "2028-05-31T23:00:00Z", freq="h", tz="UTC")
    rows = []
    for zone in ZONES:
        for ts in timestamps:
            local_ts = ts.tz_convert(LOCAL_TZ)
            match = profiles[(profiles["zone"] == zone) & (profiles["month"] == local_ts.month) & (profiles["hour_local"] == local_ts.hour)]
            if match.empty:
                p50 = float(work.loc[work["zone"] == zone, "price_eur_mwh"].median())
                sigma = float(work.loc[work["zone"] == zone, "price_eur_mwh"].std())
            else:
                p50 = float(match["median"].iloc[0])
                sigma = float(match["std"].iloc[0])
            years = max(0.0, (ts - timestamps[0]) / pd.Timedelta(days=365))
            width = max(25.0, sigma * (1.5 + 0.5 * years))
            rows.append({"zone": zone, "timestamp_utc": ts, "p025": p50 - width, "p50": p50, "p975": p50 + width, "horizon_years": years})
    return pd.DataFrame(rows)

