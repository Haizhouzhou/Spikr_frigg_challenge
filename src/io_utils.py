from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DATA_CLEANING_DIR,
    DATA_DIR,
    DATA_RAW_AUDIT_DIR,
    DATA_RAW_DIR,
    LOGS_DIR,
    METADATA_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
)

RAW_SUBDIRS = [
    "electricity_maps",
    "energy_charts",
    "open_meteo",
    "mibgas",
    "omie",
    "ember",
    "eurostat",
    "esios_ree",
    "entsoe",
    "eraa_2025",
    "manual_downloads",
]


def ensure_dirs() -> None:
    for path in [DATA_RAW_DIR, DATA_RAW_AUDIT_DIR, DATA_CLEANING_DIR, DATA_DIR, METADATA_DIR, OUTPUTS_DIR, LOGS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    for subdir in RAW_SUBDIRS:
        (DATA_RAW_DIR / subdir).mkdir(parents=True, exist_ok=True)
    for subdir in ["fallback", "final"]:
        (OUTPUTS_DIR / subdir).mkdir(parents=True, exist_ok=True)


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def _stamp(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def _redact_tokens(obj: Any) -> Any:
    if isinstance(obj, str):
        text = obj
        for env_name in ("ELECTRICITY_MAPS_TOKEN", "EMBER_API_KEY", "ESIOS_TOKEN", "ENTSOE_API_KEY"):
            secret = os.getenv(env_name)
            if secret:
                text = text.replace(secret, "<redacted>")
        return text
    if isinstance(obj, dict):
        redacted = {}
        for key, value in obj.items():
            key_lower = str(key).lower()
            if any(token_word in key_lower for token_word in ("token", "apikey", "api_key", "authorization")) or key_lower in {"key", "api-key"}:
                redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact_tokens(value)
        return redacted
    if isinstance(obj, list):
        return [_redact_tokens(item) for item in obj]
    return obj


def save_raw_snapshot(df_or_json: Any, source: str, dataset: str, fetched_at_utc: pd.Timestamp) -> Path:
    """Save a raw, immutable-ish snapshot under data_raw/<source>/ without secrets."""
    ensure_dirs()
    source_dir = DATA_RAW_DIR / _safe_name(source)
    source_dir.mkdir(parents=True, exist_ok=True)
    base = source_dir / f"{_safe_name(dataset)}__fetched_{_stamp(fetched_at_utc)}"

    if isinstance(df_or_json, pd.DataFrame):
        path = base.with_suffix(".csv")
        df_or_json.to_csv(path, index=False)
        return path

    path = base.with_suffix(".json")
    with path.open("w", encoding="utf-8") as f:
        json.dump(_redact_tokens(df_or_json), f, ensure_ascii=False, indent=2, default=str)
    return path


def write_parquet_or_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
            return path
        except Exception:
            fallback = path.with_suffix(path.suffix + ".csv")
            df.to_csv(fallback, index=False)
            return fallback
    df.to_csv(path, index=False)
    return path


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=True)
    except Exception:
        pass


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def assert_available(df: pd.DataFrame, as_of_utc: pd.Timestamp, name: str) -> None:
    """Validate availability only. Future-valid forecasts are legal if issued before as-of."""
    if "available_at_utc" not in df.columns:
        raise ValueError(f"{name} must contain available_at_utc")
    available_at = pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce")
    if available_at.isna().any():
        raise ValueError(f"{name} contains unparseable available_at_utc values")
    as_of = pd.Timestamp(as_of_utc).tz_convert("UTC")
    leaked = available_at > as_of
    if leaked.any():
        first = df.loc[leaked].head(5).to_dict(orient="records")
        raise ValueError(f"{name} has rows unavailable at {as_of.isoformat()}: {first}")


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_redact_tokens(payload), f, ensure_ascii=False, indent=2, default=str)
    return path
