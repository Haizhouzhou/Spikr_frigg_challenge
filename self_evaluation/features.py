from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from src.models.lgbm_quantile import feature_columns_for_set

from self_evaluation.config import (
    LABEL_COLUMNS,
    NON_FEATURE_COLUMNS,
    WEATHER_COLUMN_PREFIXES,
    WEATHER_DERIVED_COLUMNS,
    WEATHER_EXACT_COLUMNS,
)


def is_weather_column(column: str) -> bool:
    if column in WEATHER_EXACT_COLUMNS or column in WEATHER_DERIVED_COLUMNS:
        return True
    return any(column.startswith(prefix) for prefix in WEATHER_COLUMN_PREFIXES)


def filter_feature_columns(feature_cols: Iterable[str], weather_mode: str) -> list[str]:
    cols = [col for col in feature_cols if col not in LABEL_COLUMNS and col not in NON_FEATURE_COLUMNS]
    if weather_mode == "strict_no_weather":
        cols = [col for col in cols if not is_weather_column(col)]
    elif weather_mode != "weather_archive_assumption":
        raise ValueError(f"Unknown weather mode {weather_mode!r}")
    return list(cols)


def selected_feature_columns(all_mode_features: list[str], feature_set: str) -> list[str]:
    cols = feature_columns_for_set(all_mode_features, feature_set)
    return [col for col in cols if col not in LABEL_COLUMNS and col not in NON_FEATURE_COLUMNS]


def assert_no_labels_in_features(feature_cols: Iterable[str]) -> None:
    bad = sorted(set(feature_cols) & LABEL_COLUMNS)
    if bad:
        raise ValueError(f"Label columns leaked into features: {bad}")


def assert_same_feature_vocabulary_by_zone(frames: dict[str, pd.DataFrame], feature_cols: list[str]) -> None:
    for zone, frame in frames.items():
        missing = [col for col in feature_cols if col not in frame.columns]
        if missing:
            raise ValueError(f"{zone} missing feature columns: {missing[:20]}")
    zones = list(frames)
    if len(zones) < 2:
        return
    reference = list(frames[zones[0]][feature_cols].columns)
    for zone in zones[1:]:
        got = list(frames[zone][feature_cols].columns)
        if got != reference:
            raise ValueError(f"Feature columns differ: {zones[0]} vs {zone}")


def no_electricity_maps_columns(frame: pd.DataFrame) -> bool:
    columns_ok = not any("electricity_maps" in col.lower() or "electricity maps" in col.lower() for col in frame.columns)
    if "source" not in frame.columns:
        return columns_ok
    source_ok = not frame["source"].astype(str).str.lower().str.contains("electricity_maps|electricity maps", regex=True).any()
    return columns_ok and source_ok


def numeric_feature_columns(frame: pd.DataFrame, candidates: Iterable[str]) -> list[str]:
    cols = []
    for col in candidates:
        if col in frame.columns and pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(col)
    return cols
