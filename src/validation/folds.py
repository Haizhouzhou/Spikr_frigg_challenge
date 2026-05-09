from __future__ import annotations

import pandas as pd


def add_validation_fold_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp_utc"], utc=True, errors="coerce")
    max_ts = ts.max()
    month = out.get("month", ts.dt.month)
    is_monday = out.get("is_monday", ts.dt.dayofweek.eq(0))
    out["fold_recent_spring_mondays"] = is_monday.astype(bool) & month.isin([3, 4, 5]) & (ts >= max_ts - pd.Timedelta(days=180))
    out["fold_recent_mondays"] = is_monday.astype(bool) & (ts >= max_ts - pd.Timedelta(days=180))
    out["fold_all_mondays"] = is_monday.astype(bool)
    out["fold_rolling_all_days"] = ts >= max_ts - pd.Timedelta(days=90)
    out["fold_last_30_days"] = ts >= max_ts - pd.Timedelta(days=30)
    return out


def weighted_validation_score(scores: dict[str, float]) -> float:
    parts = [
        ("recent_spring_mondays", 0.50),
        ("recent_mondays", 0.30),
        ("rolling_all_days", 0.20),
    ]
    total = 0.0
    weight = 0.0
    for key, w in parts:
        value = scores.get(key)
        if value == value:
            total += w * float(value)
            weight += w
    return total / weight if weight else float("nan")

