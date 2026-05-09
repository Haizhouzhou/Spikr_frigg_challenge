from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, DATA_RAW_DIR
from src.io_utils import assert_available, utc_now, write_parquet_or_csv
from src.preprocessing.aggregate_mtu import aggregate_15min_prices_to_hourly

PRICE_SCHEMA = [
    "zone",
    "timestamp_utc",
    "price_eur_mwh",
    "source",
    "available_at_utc",
    "resolution_original",
    "aggregated_from_15min_flag",
]


def _first_existing(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {str(col).lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def unify_price_frame(df: pd.DataFrame, source: str, default_zone: str | None = None, fetched_at_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=PRICE_SCHEMA)
    timestamp_col = _first_existing(list(df.columns), ["timestamp_utc", "datetime", "time", "date", "delivery_start", "timestamp"])
    price_col = _first_existing(list(df.columns), ["price_eur_mwh", "price", "value", "price_eur_per_mwh"])
    if timestamp_col is None or price_col is None:
        return pd.DataFrame(columns=PRICE_SCHEMA)
    work = df.copy()
    if "zone" not in work.columns:
        work["zone"] = default_zone or "unknown"
    resolution = "15min" if pd.to_datetime(work[timestamp_col], utc=True, errors="coerce").sort_values().diff().dropna().min() == pd.Timedelta(minutes=15) else "unknown"
    if resolution == "15min":
        out = aggregate_15min_prices_to_hourly(work, timestamp_col, price_col)
        out["source"] = source
        out["resolution_original"] = "15min"
    else:
        out = pd.DataFrame(
            {
                "zone": work["zone"],
                "timestamp_utc": pd.to_datetime(work[timestamp_col], utc=True, errors="coerce"),
                "price_eur_mwh": pd.to_numeric(work[price_col], errors="coerce"),
                "source": source,
                "resolution_original": resolution,
                "aggregated_from_15min_flag": False,
            }
        )
    if "available_at_utc" in work.columns and len(work) == len(out):
        out["available_at_utc"] = pd.to_datetime(work["available_at_utc"], utc=True, errors="coerce")
    else:
        out["available_at_utc"] = fetched_at_utc or utc_now()
    out = out[PRICE_SCHEMA].dropna(subset=["timestamp_utc", "price_eur_mwh"])
    return out


def clean_prices() -> Path:
    frames = []
    for source_dir in [DATA_RAW_DIR / "entsoe", DATA_RAW_DIR / "energy_charts", DATA_RAW_DIR / "omie"]:
        for path in sorted(source_dir.glob("*.csv")):
            try:
                raw = pd.read_csv(path)
                frames.append(unify_price_frame(raw, source_dir.name, fetched_at_utc=utc_now()))
            except Exception:
                continue
    if frames:
        prices = pd.concat(frames, ignore_index=True)
        prices["timestamp_utc"] = pd.to_datetime(prices["timestamp_utc"], utc=True, errors="coerce")
        prices["available_at_utc"] = pd.to_datetime(prices["available_at_utc"], utc=True, errors="coerce")
        prices = prices.dropna(subset=["timestamp_utc", "available_at_utc", "price_eur_mwh"])
        prices = prices.loc[prices["available_at_utc"] <= AS_OF_UTC].copy()
        source_priority = {"energy_charts": 1, "omie": 2, "entsoe": 3}
        prices["_source_priority"] = prices["source"].map(source_priority).fillna(0)
        prices = (
            prices.sort_values(["zone", "timestamp_utc", "available_at_utc", "_source_priority"])
            .drop_duplicates(["zone", "timestamp_utc"], keep="last")
            .drop(columns=["_source_priority"])
        )
        assert_available(prices, AS_OF_UTC, "clean_prices")
    else:
        prices = pd.DataFrame(columns=PRICE_SCHEMA)
    out_path = write_parquet_or_csv(prices, DATA_DIR / "prices.parquet")
    return out_path


def _main() -> None:
    argparse.ArgumentParser(description="Clean raw price snapshots.").parse_args()
    print(clean_prices())


if __name__ == "__main__":
    _main()
