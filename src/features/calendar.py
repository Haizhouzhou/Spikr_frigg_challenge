from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOCAL_TZ


def build_calendar_frame(timestamps_utc: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    utc = pd.to_datetime(pd.Series(timestamps_utc), utc=True, errors="coerce")
    local = utc.dt.tz_convert(LOCAL_TZ)
    hour_utc = utc.dt.hour.astype(int)
    hour_local = local.dt.hour.astype(int)
    dow = local.dt.dayofweek.astype(int)
    month = local.dt.month.astype(int)
    out = pd.DataFrame(
        {
            "timestamp_utc": utc,
            "timestamp_local": [ts.isoformat() for ts in local],
            "hour_utc": hour_utc,
            "hour_local": hour_local,
            "hour_sin": np.sin(2 * np.pi * hour_local / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour_local / 24.0),
            "day_of_week_local": dow,
            "is_monday": dow.eq(0),
            "is_weekend": dow.isin([5, 6]),
            "is_workday": ~dow.isin([5, 6]),
            "is_workday_after_weekend": dow.eq(0),
            "month": month,
            "month_sin": np.sin(2 * np.pi * month / 12.0),
            "month_cos": np.cos(2 * np.pi * month / 12.0),
            "is_morning_ramp": hour_local.between(6, 9, inclusive="both"),
            "is_solar_noon": hour_local.between(10, 15, inclusive="both"),
            "is_evening_ramp": hour_local.between(17, 21, inclusive="both"),
            "local_date": [ts.date().isoformat() for ts in local],
        }
    )
    delivery_start = utc.iloc[0].tz_convert(LOCAL_TZ).date()
    out["is_local_delivery_day_tail"] = [ts.date() != delivery_start for ts in local]
    return out

