from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, ZONES
from src.features.build_calendar import build_calendar_features
from src.features.build_price_lags import build_price_lag_features
from src.features.build_weather_features import build_weather_features
from src.io_utils import write_parquet_or_csv
from src.time_grid import make_eval_grid


def _read_optional_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        csv_fallback = path.with_suffix(path.suffix + ".csv")
        if csv_fallback.exists():
            return pd.read_csv(csv_fallback)
        return pd.DataFrame()
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _build_zone_features(zone: str, prices: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    grid = build_calendar_features(make_eval_grid())
    price_lags = build_price_lag_features(prices, zone, grid)
    weather_features = build_weather_features(weather, zone, grid)
    df = grid.merge(price_lags.drop(columns=["is_local_delivery_day_tail"], errors="ignore"), on="timestamp_utc", how="left")
    df = df.merge(weather_features, on="timestamp_utc", how="left")
    df["zone"] = zone
    df["available_at_utc"] = AS_OF_UTC
    df["timestamp_local"] = [pd.Timestamp(ts).isoformat() for ts in df["timestamp_local"]]
    ordered = [
        "zone",
        "timestamp_utc",
        "available_at_utc",
        "timestamp_local",
        "timestamp_submission_str",
        "local_hour",
        "local_date",
        "local_delivery_day",
        "is_local_delivery_day_tail",
        "local_dayofweek",
        "local_month",
        "is_weekend",
        "sunday_same_local_hour_price",
        "same_daytype_lag_168h",
        "latest_known_same_local_hour_price",
        "latest_known_same_local_hour_lag_hours",
        "is_exact_24h_lag_available",
        "temperature_2m",
        "wind_speed_100m",
        "shortwave_radiation",
        "cloud_cover",
        "precipitation",
        "weather_forecast_model",
    ]
    for col in ordered:
        if col not in df.columns:
            df[col] = pd.NA
    return df[ordered]


def build_all_features() -> dict[str, Path]:
    prices = _read_optional_table(DATA_DIR / "prices.parquet")
    weather = _read_optional_table(DATA_DIR / "weather.parquet")
    outputs = {}
    frames = {}
    for zone in ZONES:
        frames[zone] = _build_zone_features(zone, prices, weather)
    columns = list(frames[ZONES[0]].columns)
    for zone, frame in frames.items():
        if list(frame.columns) != columns:
            raise ValueError(f"Feature columns for {zone} differ from {ZONES[0]}")
    outputs["DE-LU"] = write_parquet_or_csv(frames["DE-LU"], DATA_DIR / "feature_store_de_lu.parquet")
    outputs["ES"] = write_parquet_or_csv(frames["ES"], DATA_DIR / "feature_store_es.parquet")
    return outputs


def _main() -> None:
    argparse.ArgumentParser(description="Build final offline feature stores.").parse_args()
    print(build_all_features())


if __name__ == "__main__":
    _main()
