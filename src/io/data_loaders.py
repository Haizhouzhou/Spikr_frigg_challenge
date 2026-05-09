from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, LOCAL_TZ, ZONES


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        csv_fallback = path.with_suffix(path.suffix + ".csv")
        if csv_fallback.exists():
            return pd.read_csv(csv_fallback)
        raise FileNotFoundError(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _utc(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
    return out


def load_prices() -> pd.DataFrame:
    df = _utc(read_table(DATA_DIR / "prices.parquet"), ["timestamp_utc", "available_at_utc"])
    required = {"zone", "timestamp_utc", "price_eur_mwh", "available_at_utc", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"prices missing columns: {sorted(missing)}")
    df["price_eur_mwh"] = pd.to_numeric(df["price_eur_mwh"], errors="coerce")
    df = df.dropna(subset=["zone", "timestamp_utc", "available_at_utc", "price_eur_mwh"])
    return df.sort_values(["zone", "timestamp_utc", "available_at_utc"]).drop_duplicates(["zone", "timestamp_utc"], keep="last")


def load_weather() -> pd.DataFrame:
    df = _utc(read_table(DATA_DIR / "weather.parquet"), ["timestamp_utc", "available_at_utc"])
    required = {"zone", "timestamp_utc", "available_at_utc"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"weather missing columns: {sorted(missing)}")
    return df.dropna(subset=["zone", "timestamp_utc"]).sort_values(["zone", "timestamp_utc"]).drop_duplicates(["zone", "timestamp_utc"], keep="last")


def load_fuel() -> pd.DataFrame:
    df = _utc(read_table(DATA_DIR / "fuel_features.parquet"), ["timestamp_utc", "available_at_utc"])
    required = {"timestamp_utc", "available_at_utc", "regional_gas_proxy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"fuel_features missing columns: {sorted(missing)}")
    return df.dropna(subset=["timestamp_utc", "available_at_utc"]).sort_values(["timestamp_utc", "available_at_utc"]).drop_duplicates(["timestamp_utc"], keep="last")


def load_eval_feature_store(zone: str) -> pd.DataFrame:
    if zone not in ZONES:
        raise ValueError(f"Unknown zone {zone!r}")
    suffix = "de_lu" if zone == "DE-LU" else "es"
    return _utc(read_table(DATA_DIR / f"feature_store_{suffix}.parquet"), ["timestamp_utc", "available_at_utc"])


def add_local_time_columns(df: pd.DataFrame, timestamp_col: str = "timestamp_utc") -> pd.DataFrame:
    out = df.copy()
    utc = pd.to_datetime(out[timestamp_col], utc=True, errors="coerce")
    local = utc.dt.tz_convert(LOCAL_TZ)
    out["timestamp_local"] = [ts.isoformat() for ts in local]
    out["local_date"] = [ts.date().isoformat() for ts in local]
    out["local_hour"] = local.dt.hour.astype(int)
    out["day_of_week_local"] = local.dt.dayofweek.astype(int)
    out["month"] = local.dt.month.astype(int)
    return out

