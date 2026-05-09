from __future__ import annotations

import pandas as pd

WEATHER_FEATURES = [
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]


def build_weather_features(weather: pd.DataFrame, zone: str, grid: pd.DataFrame) -> pd.DataFrame:
    base = grid[["timestamp_utc"]].copy()
    if weather.empty:
        for col in WEATHER_FEATURES:
            base[col] = pd.NA
        base["weather_forecast_model"] = pd.NA
        return base
    work = weather.loc[weather["zone"] == zone].copy()
    if work.empty:
        for col in WEATHER_FEATURES:
            base[col] = pd.NA
        base["weather_forecast_model"] = pd.NA
        return base
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    keep = ["timestamp_utc", *[col for col in WEATHER_FEATURES if col in work.columns]]
    if "forecast_model" in work.columns:
        keep.append("forecast_model")
    merged = base.merge(work[keep], on="timestamp_utc", how="left")
    for col in WEATHER_FEATURES:
        if col not in merged.columns:
            merged[col] = pd.NA
    if "forecast_model" in merged.columns:
        merged = merged.rename(columns={"forecast_model": "weather_forecast_model"})
    else:
        merged["weather_forecast_model"] = pd.NA
    return merged[["timestamp_utc", *WEATHER_FEATURES, "weather_forecast_model"]]

