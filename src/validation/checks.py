from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import ZONES


def assert_no_electricity_maps_columns(df: pd.DataFrame, name: str) -> None:
    bad = [col for col in df.columns if "electricity" in col.lower() and "maps" in col.lower()]
    if bad:
        raise ValueError(f"{name} contains Electricity Maps columns: {bad}")
    if "source" in df.columns:
        values = df["source"].astype(str).str.lower()
        if values.str.contains("electricity_maps|electricity maps", regex=True).any():
            raise ValueError(f"{name} contains Electricity Maps source rows")


def assert_no_electricity_maps_paths(paths: list[Path | str]) -> None:
    bad = [str(path) for path in paths if "electricity_maps" in str(path).lower() or "electricity maps" in str(path).lower()]
    if bad:
        raise ValueError(f"Final artifact list contains Electricity Maps paths: {bad[:5]}")


def assert_same_feature_vocabulary(frames: dict[str, pd.DataFrame], feature_cols: list[str]) -> None:
    for zone in ZONES:
        if zone not in frames:
            raise ValueError(f"Missing frame for {zone}")
        missing = [col for col in feature_cols if col not in frames[zone].columns]
        if missing:
            raise ValueError(f"{zone} missing feature columns: {missing[:20]}")
    ref = list(frames[ZONES[0]][feature_cols].columns)
    for zone in ZONES[1:]:
        got = list(frames[zone][feature_cols].columns)
        if got != ref:
            raise ValueError(f"Feature columns differ: {ZONES[0]} vs {zone}")


def assert_no_feature_availability_leak(df: pd.DataFrame, name: str) -> None:
    if {"feature_available_at_utc", "simulated_as_of_utc"} <= set(df.columns):
        available = pd.to_datetime(df["feature_available_at_utc"], utc=True, errors="coerce")
        as_of = pd.to_datetime(df["simulated_as_of_utc"], utc=True, errors="coerce")
        leaked = available > as_of
        if leaked.any():
            raise ValueError(f"{name} has feature availability leakage in {int(leaked.sum())} rows")


def assert_submission_ready_values(df: pd.DataFrame) -> None:
    for zone in ZONES:
        cols = [f"{zone} p025", f"{zone} p50", f"{zone} p975"]
        for col in cols:
            if col not in df.columns:
                raise ValueError(f"Missing submission column {col}")
            if pd.to_numeric(df[col], errors="coerce").isna().any():
                raise ValueError(f"Non-numeric or missing values in {col}")

