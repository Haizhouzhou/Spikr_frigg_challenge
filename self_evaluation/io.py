from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from self_evaluation.config import DATA_DIR, ZONE_KEYS, ZONES


def zone_key(zone: str) -> str:
    return ZONE_KEYS[zone]


def smoke_suffix(smoke: bool) -> str:
    return "_smoke" if smoke else ""


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_matrix(zone: str, smoke: bool = False) -> pd.DataFrame:
    path = DATA_DIR / f"model_matrix_all_days_{zone_key(zone)}{smoke_suffix(smoke)}.parquet"
    df = pd.read_parquet(path)
    return normalise_matrix(df)


def load_eval_features(zone: str, smoke: bool = False) -> pd.DataFrame:
    path = DATA_DIR / f"eval_features_{zone_key(zone)}{smoke_suffix(smoke)}.parquet"
    df = pd.read_parquet(path)
    return normalise_matrix(df)


def load_all_matrices(smoke: bool = False) -> dict[str, pd.DataFrame]:
    return {zone: load_matrix(zone, smoke=smoke) for zone in ZONES}


def load_all_eval_features(smoke: bool = False) -> dict[str, pd.DataFrame]:
    return {zone: load_eval_features(zone, smoke=smoke) for zone in ZONES}


def load_feature_columns(smoke: bool = False) -> list[str]:
    report_path = DATA_DIR / "metadata" / f"model_matrix_report{smoke_suffix(smoke)}.json"
    if report_path.exists():
        report = read_json(report_path)
        return list(report["feature_columns"])
    df = load_matrix(ZONES[0], smoke=smoke)
    excluded = {
        "timestamp_utc",
        "timestamp_local",
        "local_date",
        "zone",
        "target_day_utc",
        "simulated_as_of_utc",
        "price_eur_mwh",
        "target_delta",
        "label_available_at_utc",
    }
    return [col for col in df.columns if col not in excluded]


def normalise_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "timestamp_utc",
        "target_day_utc",
        "simulated_as_of_utc",
        "weather_available_at_utc",
        "feature_available_at_utc",
        "label_available_at_utc",
    ]:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
    if "target_delta" not in out.columns and {"price_eur_mwh", "previous_known_curve_same_local_hour_price"} <= set(out.columns):
        out["target_delta"] = pd.to_numeric(out["price_eur_mwh"], errors="coerce") - pd.to_numeric(
            out["previous_known_curve_same_local_hour_price"], errors="coerce"
        )
    return out


def read_csv_optional(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_parquet_optional(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_parquet(path)


def bool_value(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    if pd.isna(value):
        return False
    return bool(value)


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.map(bool_value).astype(bool)
