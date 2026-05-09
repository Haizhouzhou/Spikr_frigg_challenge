from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOCAL_TZ


def _history_with_local(prices: pd.DataFrame, zone: str) -> pd.DataFrame:
    hist = prices.loc[prices["zone"] == zone, ["timestamp_utc", "price_eur_mwh", "available_at_utc"]].copy()
    hist["timestamp_utc"] = pd.to_datetime(hist["timestamp_utc"], utc=True, errors="coerce")
    hist["available_at_utc"] = pd.to_datetime(hist["available_at_utc"], utc=True, errors="coerce")
    hist["price_eur_mwh"] = pd.to_numeric(hist["price_eur_mwh"], errors="coerce")
    hist = hist.dropna().sort_values("timestamp_utc")
    local = hist["timestamp_utc"].dt.tz_convert(LOCAL_TZ)
    hist["local_date"] = [ts.date().isoformat() for ts in local]
    hist["hour_local"] = local.dt.hour.astype(int)
    return hist


def _curve_summary(curve: pd.DataFrame, local_hour: int) -> dict:
    ordered = curve.sort_values("hour_local")
    same_hour = ordered.loc[ordered["hour_local"] == local_hour, "price_eur_mwh"]
    p = ordered["price_eur_mwh"]
    midday = ordered.loc[ordered["hour_local"].between(10, 15), "price_eur_mwh"]
    evening = ordered.loc[ordered["hour_local"].between(17, 21), "price_eur_mwh"]
    morning = ordered.loc[ordered["hour_local"].between(6, 9), "price_eur_mwh"]
    return {
        "previous_known_curve_same_local_hour_price": float(same_hour.iloc[-1]) if not same_hour.empty else np.nan,
        "previous_known_curve_mean": float(p.mean()),
        "previous_known_curve_min": float(p.min()),
        "previous_known_curve_max": float(p.max()),
        "previous_known_curve_std": float(p.std(ddof=0)) if len(p) > 1 else 0.0,
        "previous_known_curve_midday_min": float(midday.min()) if not midday.empty else float(p.min()),
        "previous_known_curve_evening_peak": float(evening.max()) if not evening.empty else float(p.max()),
        "previous_known_curve_morning_peak": float(morning.max()) if not morning.empty else float(p.max()),
        "previous_known_curve_cannibalization_depth": float((evening.max() if not evening.empty else p.max()) - (midday.min() if not midday.empty else p.min())),
        "previous_known_curve_peak_to_trough": float(p.max() - p.min()),
        "previous_known_curve_ramp_evening": float(evening.max() - midday.min()) if not evening.empty and not midday.empty else 0.0,
        "previous_known_curve_ramp_morning": float(morning.max() - p.iloc[0]) if not morning.empty else 0.0,
    }


def build_previous_known_curve_features(prices: pd.DataFrame, zone: str, targets: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    hist = _history_with_local(prices, zone)
    rows: list[dict] = []
    report_rows: list[dict] = []
    asof_cache: dict[pd.Timestamp, tuple[pd.DataFrame, str | None, pd.DataFrame, pd.Timestamp | pd.NaT, int]] = {}
    summary_cache: dict[tuple[pd.Timestamp, int], dict] = {}
    for row in targets.itertuples(index=False):
        target = pd.Timestamp(row.timestamp_utc).tz_convert("UTC")
        as_of = pd.Timestamp(row.simulated_as_of_utc).tz_convert("UTC")
        target_local = target.tz_convert(LOCAL_TZ)
        if as_of not in asof_cache:
            legal_for_asof = hist[hist["available_at_utc"] <= as_of]
            complete_dates = [
                local_date
                for local_date, grp in legal_for_asof.groupby("local_date", sort=False)
                if len(grp["hour_local"].unique()) >= 23
            ]
            if complete_dates:
                cached_curve_date = max(complete_dates)
                cached_curve = legal_for_asof[legal_for_asof["local_date"] == cached_curve_date].copy()
                cached_available = cached_curve["available_at_utc"].max()
                cached_count = int(len(cached_curve))
            else:
                cached_curve_date = None
                cached_curve = pd.DataFrame()
                cached_available = pd.NaT
                cached_count = 0
            asof_cache[as_of] = (legal_for_asof, cached_curve_date, cached_curve, cached_available, cached_count)
        legal, curve_date, curve, available_at, row_count = asof_cache[as_of]
        values = {"timestamp_utc": target}
        cache_key = (as_of, int(target_local.hour))
        if curve_date is not None and not curve.empty:
            if cache_key not in summary_cache:
                summary_cache[cache_key] = _curve_summary(curve, int(target_local.hour))
            values.update(summary_cache[cache_key])
            values["previous_known_curve_lag_hours"] = float((target - curve["timestamp_utc"].max()) / pd.Timedelta(hours=1))
            values["previous_known_curve_available"] = True
        else:
            same_hour = legal[legal["hour_local"] == int(target_local.hour)].tail(1)
            fallback_price = float(same_hour["price_eur_mwh"].iloc[-1]) if not same_hour.empty else np.nan
            values.update(
                {
                    "previous_known_curve_same_local_hour_price": fallback_price,
                    "previous_known_curve_lag_hours": np.nan,
                    "previous_known_curve_available": False,
                    "previous_known_curve_mean": fallback_price,
                    "previous_known_curve_min": fallback_price,
                    "previous_known_curve_max": fallback_price,
                    "previous_known_curve_std": 0.0,
                    "previous_known_curve_midday_min": fallback_price,
                    "previous_known_curve_evening_peak": fallback_price,
                    "previous_known_curve_morning_peak": fallback_price,
                    "previous_known_curve_cannibalization_depth": 0.0,
                    "previous_known_curve_peak_to_trough": 0.0,
                    "previous_known_curve_ramp_evening": 0.0,
                    "previous_known_curve_ramp_morning": 0.0,
                }
            )
        rows.append(values)
        report_rows.append(
            {
                "zone": zone,
                "target_timestamp_utc": target.isoformat(),
                "as_of_utc": as_of.isoformat(),
                "latest_known_delivery_date_local": curve_date,
                "previous_known_curve_available_at_utc": available_at.isoformat() if pd.notna(available_at) else None,
                "previous_known_curve_row_count": row_count,
            }
        )
    return pd.DataFrame(rows), report_rows
