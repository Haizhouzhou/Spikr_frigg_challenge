from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, DATA_RAW_DIR
from src.io_utils import assert_available, write_parquet_or_csv

WEATHER_SCHEMA = [
    "zone",
    "timestamp_utc",
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
    "forecast_model",
    "available_at_utc",
]


def clean_weather() -> Path:
    frames = []
    for path in sorted((DATA_RAW_DIR / "open_meteo").glob("*weighted*.csv")):
        try:
            raw = pd.read_csv(path)
            for col in ["timestamp_utc", "available_at_utc"]:
                raw[col] = pd.to_datetime(raw[col], utc=True, errors="coerce")
            if "forecast_model" not in raw.columns and "forecast_model_used" in raw.columns:
                raw["forecast_model"] = raw["forecast_model_used"]
            frames.append(raw)
        except Exception:
            continue
    if frames:
        weather = pd.concat(frames, ignore_index=True)
        keep = [col for col in WEATHER_SCHEMA if col in weather.columns]
        weather = weather[keep]
        for col in WEATHER_SCHEMA:
            if col not in weather.columns:
                weather[col] = pd.NA
        weather = weather[WEATHER_SCHEMA].dropna(subset=["zone", "timestamp_utc", "available_at_utc"])
        weather = weather.sort_values(["zone", "timestamp_utc", "available_at_utc"]).drop_duplicates(["zone", "timestamp_utc"], keep="last")
        assert_available(weather, AS_OF_UTC, "clean_weather")
    else:
        weather = pd.DataFrame(columns=WEATHER_SCHEMA)
    out_path = write_parquet_or_csv(weather, DATA_DIR / "weather.parquet")
    return out_path


def _main() -> None:
    argparse.ArgumentParser(description="Clean weighted Open-Meteo weather snapshots.").parse_args()
    print(clean_weather())


if __name__ == "__main__":
    _main()
