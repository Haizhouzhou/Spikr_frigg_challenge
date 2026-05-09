from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_BASE_FEATURES = [
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]


def build_weather_features(weather: pd.DataFrame, zone: str, targets: pd.DataFrame) -> pd.DataFrame:
    base = targets[["timestamp_utc"]].copy()
    work = weather.loc[weather["zone"] == zone].copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    keep = ["timestamp_utc", *[col for col in WEATHER_BASE_FEATURES if col in work.columns]]
    if "available_at_utc" in work.columns:
        keep.append("available_at_utc")
    if "forecast_model" in work.columns:
        keep.append("forecast_model")
    merged = base.merge(work[keep].drop_duplicates("timestamp_utc", keep="last"), on="timestamp_utc", how="left")
    for col in WEATHER_BASE_FEATURES:
        if col not in merged.columns:
            merged[col] = np.nan
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    if "available_at_utc" in merged.columns:
        merged = merged.rename(columns={"available_at_utc": "weather_available_at_utc"})
    else:
        merged["weather_available_at_utc"] = pd.NaT
    if "forecast_model" not in merged.columns:
        merged["forecast_model"] = "unknown"
    merged["wind_speed_100m_cubed_capped"] = np.minimum(merged["wind_speed_100m"].clip(lower=0), 25.0) ** 3
    merged["solar_proxy"] = merged["shortwave_radiation"].clip(lower=0)
    merged["wind_proxy"] = merged["wind_speed_100m_cubed_capped"]
    temp = merged["temperature_2m"]
    merged["cooling_degree_proxy"] = (temp - 22.0).clip(lower=0)
    merged["heating_degree_proxy"] = (15.0 - temp).clip(lower=0)
    merged["load_proxy"] = 1.0 + merged["cooling_degree_proxy"] + merged["heating_degree_proxy"]
    solar_scale = merged["solar_proxy"].quantile(0.95)
    wind_scale = merged["wind_proxy"].quantile(0.95)
    solar_scale = float(solar_scale) if pd.notna(solar_scale) and solar_scale > 0 else 1.0
    wind_scale = float(wind_scale) if pd.notna(wind_scale) and wind_scale > 0 else 1.0
    merged["renewable_share_proxy"] = merged["solar_proxy"] / solar_scale + merged["wind_proxy"] / wind_scale
    merged["residual_load_proxy"] = merged["load_proxy"] - 0.7 * merged["solar_proxy"] / solar_scale - 0.7 * merged["wind_proxy"] / wind_scale
    merged["solar_ramp_proxy"] = merged["solar_proxy"].diff().fillna(0.0)
    merged["wind_ramp_proxy"] = merged["wind_proxy"].diff().fillna(0.0)
    merged["residual_load_ramp"] = merged["residual_load_proxy"].diff().fillna(0.0)
    return merged

