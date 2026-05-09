from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOCAL_TZ

PRICE_LAGS = [24, 48, 72, 96, 120, 144, 168, 336]
ROLLING_WINDOWS = {
    "24h": pd.Timedelta(hours=24),
    "7d": pd.Timedelta(days=7),
    "14d": pd.Timedelta(days=14),
    "28d": pd.Timedelta(days=28),
}


def _prepare_zone_history(prices: pd.DataFrame, zone: str) -> pd.DataFrame:
    hist = prices.loc[prices["zone"] == zone, ["timestamp_utc", "price_eur_mwh", "available_at_utc"]].copy()
    hist["timestamp_utc"] = pd.to_datetime(hist["timestamp_utc"], utc=True, errors="coerce")
    hist["available_at_utc"] = pd.to_datetime(hist["available_at_utc"], utc=True, errors="coerce")
    hist["price_eur_mwh"] = pd.to_numeric(hist["price_eur_mwh"], errors="coerce")
    hist = hist.dropna().sort_values("timestamp_utc")
    local = hist["timestamp_utc"].dt.tz_convert(LOCAL_TZ)
    hist["hour_local"] = local.dt.hour.astype(int)
    hist["day_of_week_local"] = local.dt.dayofweek.astype(int)
    return hist


def build_price_lag_features(prices: pd.DataFrame, zone: str, targets: pd.DataFrame) -> pd.DataFrame:
    hist = _prepare_zone_history(prices, zone)
    by_ts = hist.set_index("timestamp_utc")
    asof_cache: dict[pd.Timestamp, dict] = {}
    rows: list[dict] = []
    for row in targets.itertuples(index=False):
        target = pd.Timestamp(row.timestamp_utc).tz_convert("UTC")
        as_of = pd.Timestamp(row.simulated_as_of_utc).tz_convert("UTC")
        local = target.tz_convert(LOCAL_TZ)
        if as_of not in asof_cache:
            legal = hist[hist["available_at_utc"] <= as_of].copy()
            legal_ts = pd.DatetimeIndex(legal["timestamp_utc"])
            legal_values = legal["price_eur_mwh"].to_numpy(dtype=float)
            same_groups = {}
            for key, grp in legal.groupby(["day_of_week_local", "hour_local"], sort=False):
                same_groups[key] = (pd.DatetimeIndex(grp["timestamp_utc"]), grp["price_eur_mwh"].to_numpy(dtype=float))
            asof_cache[as_of] = {"legal": legal, "ts": legal_ts, "values": legal_values, "same_groups": same_groups}
        cached = asof_cache[as_of]
        legal = cached["legal"]
        legal_ts = cached["ts"]
        legal_values = cached["values"]
        values = {"timestamp_utc": target}
        for lag in PRICE_LAGS:
            lag_ts = target - pd.Timedelta(hours=lag)
            if lag_ts in by_ts.index:
                rec = by_ts.loc[lag_ts]
                if isinstance(rec, pd.DataFrame):
                    rec = rec.iloc[-1]
                ok = bool(pd.Timestamp(rec["available_at_utc"]).tz_convert("UTC") <= as_of)
                values[f"price_lag_{lag}h"] = float(rec["price_eur_mwh"]) if ok else np.nan
                values[f"price_lag_{lag}h_available"] = ok
            else:
                values[f"price_lag_{lag}h"] = np.nan
                values[f"price_lag_{lag}h_available"] = False

        for name, window in ROLLING_WINDOWS.items():
            left = legal_ts.searchsorted(target - window, side="left")
            right = legal_ts.searchsorted(target, side="left")
            arr = legal_values[left:right]
            values[f"rolling_{name}_mean"] = float(np.mean(arr)) if len(arr) else np.nan
            values[f"rolling_{name}_std"] = float(np.std(arr)) if len(arr) > 1 else 0.0

        group = cached["same_groups"].get((local.dayofweek, local.hour))
        if group is None:
            same_values = np.array([], dtype=float)
        else:
            g_ts, g_values = group
            right = g_ts.searchsorted(target, side="left")
            same_values = g_values[:right]
        same4 = same_values[-4:]
        same8 = same_values[-8:]
        values["rolling_last_4_same_weekday_mean"] = float(np.mean(same4)) if len(same4) else np.nan
        values["rolling_last_4_same_weekday_std"] = float(np.std(same4)) if len(same4) > 1 else 0.0
        values["rolling_last_8_same_weekday_mean"] = float(np.mean(same8)) if len(same8) else np.nan
        values["rolling_last_8_same_weekday_std"] = float(np.std(same8)) if len(same8) > 1 else 0.0

        left28 = legal_ts.searchsorted(target - pd.Timedelta(days=28), side="left")
        right28 = legal_ts.searchsorted(target, side="left")
        recent28 = legal_values[left28:right28]
        values["recent_negative_price_frequency_28d"] = float(np.mean(recent28 < 0)) if len(recent28) else 0.0
        values["recent_spike_frequency_28d"] = float(np.mean(recent28 > 200)) if len(recent28) else 0.0
        rows.append(values)
    return pd.DataFrame(rows)
