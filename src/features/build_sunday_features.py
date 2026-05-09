from __future__ import annotations

import pandas as pd

from src.config import AS_OF_UTC, LOCAL_TZ
from src.io_utils import assert_available
from src.time_grid import make_eval_grid


def _prepare_history(price_history: pd.DataFrame, zone: str) -> pd.DataFrame:
    if price_history.empty:
        return pd.DataFrame(columns=["timestamp_utc", "price_eur_mwh", "available_at_utc", "local_hour", "local_dayofweek"])
    required = {"zone", "timestamp_utc", "price_eur_mwh", "available_at_utc"}
    missing = required - set(price_history.columns)
    if missing:
        raise ValueError(f"price_history missing columns: {sorted(missing)}")
    hist = price_history.loc[price_history["zone"] == zone].copy()
    if hist.empty:
        return pd.DataFrame(columns=["timestamp_utc", "price_eur_mwh", "available_at_utc", "local_hour", "local_dayofweek"])
    hist["timestamp_utc"] = pd.to_datetime(hist["timestamp_utc"], utc=True, errors="coerce")
    hist["available_at_utc"] = pd.to_datetime(hist["available_at_utc"], utc=True, errors="coerce")
    hist["price_eur_mwh"] = pd.to_numeric(hist["price_eur_mwh"], errors="coerce")
    hist = hist.dropna(subset=["timestamp_utc", "available_at_utc", "price_eur_mwh"])
    assert_available(hist, AS_OF_UTC, f"sunday_features_history_{zone}")
    local = hist["timestamp_utc"].dt.tz_convert(LOCAL_TZ)
    hist["local_hour"] = local.dt.hour
    hist["local_dayofweek"] = local.dt.dayofweek
    return hist.sort_values(["timestamp_utc", "available_at_utc"])


def build_sunday_features(price_history: pd.DataFrame, zone: str, grid: pd.DataFrame | None = None) -> pd.DataFrame:
    targets = (grid.copy() if grid is not None else make_eval_grid()).copy()
    hist = _prepare_history(price_history, zone)
    rows = []
    for row in targets.itertuples(index=False):
        target_utc = pd.Timestamp(row.timestamp_utc).tz_convert("UTC")
        target_local = target_utc.tz_convert(LOCAL_TZ)
        local_hour = int(target_local.hour)
        target_local_date = target_local.date()

        if hist.empty:
            sunday_price = pd.NA
            same_daytype_lag_168h = pd.NA
            latest_price = pd.NA
            latest_lag_hours = pd.NA
            exact_24h = False
        else:
            sunday_candidates = hist[
                (hist["local_dayofweek"] == 6)
                & (hist["local_hour"] == local_hour)
                & (hist["timestamp_utc"] < target_utc)
            ]
            sunday_price = sunday_candidates.iloc[-1]["price_eur_mwh"] if not sunday_candidates.empty else pd.NA

            lag_168_ts = target_utc - pd.Timedelta(hours=168)
            lag_168 = hist[hist["timestamp_utc"] == lag_168_ts]
            same_daytype_lag_168h = lag_168.iloc[-1]["price_eur_mwh"] if not lag_168.empty else pd.NA

            latest_candidates = hist[(hist["local_hour"] == local_hour) & (hist["timestamp_utc"] < target_utc)]
            if latest_candidates.empty:
                latest_price = pd.NA
                latest_lag_hours = pd.NA
            else:
                latest = latest_candidates.iloc[-1]
                latest_price = latest["price_eur_mwh"]
                latest_lag_hours = (target_utc - latest["timestamp_utc"]) / pd.Timedelta(hours=1)

            lag_24_ts = target_utc - pd.Timedelta(hours=24)
            exact_24h = bool((hist["timestamp_utc"] == lag_24_ts).any())
            if bool(row.is_local_delivery_day_tail):
                exact_24h = False

        rows.append(
            {
                "timestamp_utc": target_utc,
                "zone": zone,
                "sunday_same_local_hour_price": sunday_price,
                "same_daytype_lag_168h": same_daytype_lag_168h,
                "latest_known_same_local_hour_price": latest_price,
                "latest_known_same_local_hour_lag_hours": latest_lag_hours,
                "is_exact_24h_lag_available": exact_24h,
                "is_local_delivery_day_tail": bool(row.is_local_delivery_day_tail),
                "target_local_date": target_local_date.isoformat(),
            }
        )
    return pd.DataFrame(rows)

