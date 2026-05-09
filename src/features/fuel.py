from __future__ import annotations

import numpy as np
import pandas as pd

FUEL_FEATURES = [
    "regional_gas_proxy",
    "gas_proxy_7d_mean",
    "gas_proxy_30d_mean",
    "gas_proxy_change_1d",
    "gas_proxy_change_7d",
]


def build_fuel_features(fuel: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    work = fuel.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    work["available_at_utc"] = pd.to_datetime(work["available_at_utc"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp_utc", "available_at_utc"]).sort_values("timestamp_utc")
    rows = []
    for row in targets.itertuples(index=False):
        target = pd.Timestamp(row.timestamp_utc).tz_convert("UTC")
        as_of = pd.Timestamp(row.simulated_as_of_utc).tz_convert("UTC")
        legal = work[(work["available_at_utc"] <= as_of) & (work["timestamp_utc"] <= target.floor("D"))]
        values = {"timestamp_utc": target}
        if legal.empty:
            for col in FUEL_FEATURES:
                values[col] = np.nan
            values["fuel_available"] = False
        else:
            rec = legal.iloc[-1]
            for col in FUEL_FEATURES:
                values[col] = float(rec[col]) if col in rec and pd.notna(rec[col]) else np.nan
            values["fuel_available"] = True
        rows.append(values)
    return pd.DataFrame(rows)

