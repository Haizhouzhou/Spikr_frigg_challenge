from __future__ import annotations

import pandas as pd

from src.time_grid import make_eval_grid


def build_calendar_features(grid: pd.DataFrame | None = None) -> pd.DataFrame:
    df = (grid.copy() if grid is not None else make_eval_grid()).copy()
    local = pd.to_datetime(df["timestamp_local"])
    df["local_dayofweek"] = local.dt.dayofweek
    df["local_month"] = local.dt.month
    df["is_weekend"] = df["local_dayofweek"].isin([5, 6])
    return df

