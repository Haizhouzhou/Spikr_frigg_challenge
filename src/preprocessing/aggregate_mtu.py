from __future__ import annotations

import pandas as pd


def aggregate_15min_prices_to_hourly(df: pd.DataFrame, timestamp_col: str, price_col: str) -> pd.DataFrame:
    """Aggregate SDAC quarter-hour MTU prices to hourly arithmetic means."""
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column: {timestamp_col}")
    if price_col not in df.columns:
        raise ValueError(f"Missing price column: {price_col}")
    work = df.copy()
    work["timestamp_utc"] = pd.to_datetime(work[timestamp_col], utc=True, errors="coerce")
    if work["timestamp_utc"].isna().any():
        raise ValueError("Cannot aggregate rows with unparseable timestamps")
    work["price_value"] = pd.to_numeric(work[price_col], errors="coerce")
    work["hour_utc"] = work["timestamp_utc"].dt.floor("h")

    group_cols = ["hour_utc"]
    if "zone" in work.columns:
        group_cols.insert(0, "zone")
    agg = (
        work.groupby(group_cols, as_index=False)
        .agg(price_eur_mwh=("price_value", "mean"), quarter_hour_count=("price_value", "count"))
        .rename(columns={"hour_utc": "timestamp_utc"})
    )
    agg["incomplete_hour_flag"] = agg["quarter_hour_count"] != 4
    agg["aggregated_from_15min_flag"] = True
    return agg

