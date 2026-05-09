from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, EVAL_END_UTC, EVAL_START_UTC, LOCAL_TZ, REPORTS_DIR, ZONES
from src.features.calendar import build_calendar_frame
from src.features.fuel import FUEL_FEATURES, build_fuel_features
from src.features.previous_known_curve import build_previous_known_curve_features
from src.features.price_lags import PRICE_LAGS, build_price_lag_features
from src.features.regimes import add_regime_features
from src.features.transition_priors import add_transition_prior_features
from src.features.weather_proxies import WEATHER_BASE_FEATURES, build_weather_features
from src.io.data_loaders import load_fuel, load_prices, load_weather
from src.io_utils import write_json, write_parquet_or_csv
from src.validation.checks import assert_no_electricity_maps_columns, assert_no_feature_availability_leak, assert_same_feature_vocabulary

METADATA_COLUMNS = {
    "zone",
    "timestamp_utc",
    "timestamp_local",
    "local_date",
    "target_day_utc",
    "simulated_as_of_utc",
    "feature_available_at_utc",
    "weather_available_at_utc",
    "forecast_model",
    "price_eur_mwh",
    "label_available_at_utc",
    "target_delta",
}


@dataclass
class MatrixBuildResult:
    train_by_zone: dict[str, pd.DataFrame]
    monday_by_zone: dict[str, pd.DataFrame]
    eval_by_zone: dict[str, pd.DataFrame]
    feature_cols: list[str]
    report: dict


def _target_days(prices: pd.DataFrame, smoke: bool = False) -> list[pd.Timestamp]:
    work = prices.copy()
    work["target_day_utc"] = work["timestamp_utc"].dt.floor("D")
    counts = work.groupby(["zone", "target_day_utc"]).size().reset_index(name="rows")
    complete = counts[counts["rows"] >= 24]
    by_zone = {zone: set(complete.loc[complete["zone"] == zone, "target_day_utc"]) for zone in ZONES}
    common = sorted(set.intersection(*by_zone.values()))
    start = pd.Timestamp("2024-01-15T00:00:00Z")
    days = [day for day in common if day >= start and day <= AS_OF_UTC.floor("D")]
    if smoke:
        return days[-14:]
    return days


def _make_targets(days: list[pd.Timestamp], zone: str, eval_mode: bool = False) -> pd.DataFrame:
    if eval_mode:
        timestamps = pd.date_range(EVAL_START_UTC, EVAL_END_UTC, freq="h", tz="UTC")
        simulated = [AS_OF_UTC] * len(timestamps)
    else:
        timestamps = []
        simulated = []
        for day in days:
            day = pd.Timestamp(day).tz_convert("UTC")
            as_of = day - pd.Timedelta(days=2) + pd.Timedelta(hours=21, minutes=59)
            for ts in pd.date_range(day, day + pd.Timedelta(hours=23), freq="h", tz="UTC"):
                timestamps.append(ts)
                simulated.append(as_of)
    cal = build_calendar_frame(pd.Series(timestamps))
    cal["zone"] = zone
    cal["target_day_utc"] = pd.to_datetime(cal["timestamp_utc"], utc=True).dt.floor("D")
    cal["simulated_as_of_utc"] = pd.to_datetime(simulated, utc=True)
    if eval_mode:
        cal["target_day_utc"] = EVAL_START_UTC.floor("D")
    return cal


def _attach_labels(frame: pd.DataFrame, prices: pd.DataFrame, zone: str) -> pd.DataFrame:
    labels = prices.loc[prices["zone"] == zone, ["timestamp_utc", "price_eur_mwh", "available_at_utc"]].rename(
        columns={"available_at_utc": "label_available_at_utc"}
    )
    out = frame.merge(labels, on="timestamp_utc", how="left")
    return out


def _build_base_for_zone(prices: pd.DataFrame, weather: pd.DataFrame, fuel: pd.DataFrame, zone: str, targets: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    out = targets.copy()
    previous_curve_features, curve_report = build_previous_known_curve_features(prices, zone, targets)
    for feature_df in [
        build_price_lag_features(prices, zone, targets),
        previous_curve_features,
        build_weather_features(weather, zone, targets),
        build_fuel_features(fuel, targets),
    ]:
        out = out.merge(feature_df, on="timestamp_utc", how="left")
    out["feature_available_at_utc"] = out["simulated_as_of_utc"]
    out["weather_archive_assumption"] = True
    return out, curve_report


def _base_impute(train_by_zone: dict[str, pd.DataFrame], eval_by_zone: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict]:
    report: dict[str, dict] = {}
    price_like_prefixes = ("price_lag_", "rolling_", "previous_known_curve", "prevcurve_")
    for zone in ZONES:
        train = train_by_zone[zone].copy()
        eval_df = eval_by_zone[zone].copy()
        report[zone] = {"filled": {}}
        for frame in [train, eval_df]:
            for col in ["previous_known_curve_available", "fuel_available", *[f"price_lag_{lag}h_available" for lag in PRICE_LAGS]]:
                if col in frame.columns:
                    frame[col] = frame[col].fillna(False).astype(bool)
        numeric_cols = [
            col
            for col in train.columns
            if col not in METADATA_COLUMNS
            and col != "weather_archive_assumption"
            and pd.api.types.is_numeric_dtype(train[col])
        ]
        for col in numeric_cols:
            median = pd.to_numeric(train[col], errors="coerce").median()
            if pd.isna(median):
                median = 0.0
            for frame_name, frame in [("train", train), ("eval", eval_df)]:
                values = pd.to_numeric(frame[col], errors="coerce")
                missing = int(values.isna().sum())
                if missing:
                    if col.startswith(price_like_prefixes) and "previous_known_curve_same_local_hour_price" in frame.columns:
                        values = values.fillna(pd.to_numeric(frame["previous_known_curve_same_local_hour_price"], errors="coerce"))
                    frame[col] = values.fillna(median)
                    report[zone]["filled"][f"{frame_name}:{col}"] = missing
                else:
                    frame[col] = values
        for col in WEATHER_BASE_FEATURES + FUEL_FEATURES:
            for frame in [train, eval_df]:
                if col in frame.columns:
                    frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(pd.to_numeric(train[col], errors="coerce").median()).fillna(0.0)
        train_by_zone[zone] = train
        eval_by_zone[zone] = eval_df
    return train_by_zone, eval_by_zone, report


def _feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in METADATA_COLUMNS:
            continue
        if col.endswith("_available_at_utc"):
            continue
        if col == "weather_archive_assumption":
            continue
        if pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def _final_impute(train: pd.DataFrame, eval_df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    report = {}
    for zone in ZONES:
        mask_train = train["zone"].eq(zone)
        mask_eval = eval_df["zone"].eq(zone)
        for col in feature_cols:
            if pd.api.types.is_bool_dtype(train[col]):
                train[col] = train[col].fillna(False).astype(bool)
                eval_df[col] = eval_df[col].fillna(False).astype(bool)
                continue
            median = pd.to_numeric(train.loc[mask_train, col], errors="coerce").median()
            if pd.isna(median):
                median = 0.0
            train_missing = int(pd.to_numeric(train.loc[mask_train, col], errors="coerce").isna().sum())
            eval_missing = int(pd.to_numeric(eval_df.loc[mask_eval, col], errors="coerce").isna().sum())
            train.loc[mask_train, col] = pd.to_numeric(train.loc[mask_train, col], errors="coerce").fillna(median)
            eval_df.loc[mask_eval, col] = pd.to_numeric(eval_df.loc[mask_eval, col], errors="coerce").fillna(median)
            if train_missing or eval_missing:
                report[f"{zone}:{col}"] = {"train": train_missing, "eval": eval_missing, "fill": float(median)}
    return train, eval_df, report


def build_model_matrices(smoke: bool = False) -> MatrixBuildResult:
    prices = load_prices()
    weather = load_weather()
    fuel = load_fuel()
    assert_no_electricity_maps_columns(prices, "prices")
    assert_no_electricity_maps_columns(weather, "weather")
    assert_no_electricity_maps_columns(fuel, "fuel")

    days = _target_days(prices, smoke=smoke)
    if not days:
        raise ValueError("No complete target days available for matrix construction")

    train_by_zone: dict[str, pd.DataFrame] = {}
    eval_by_zone: dict[str, pd.DataFrame] = {}
    curve_report: list[dict] = []
    for zone in ZONES:
        train_targets = _make_targets(days, zone, eval_mode=False)
        eval_targets = _make_targets([], zone, eval_mode=True)
        train_base, train_curve_report = _build_base_for_zone(prices, weather, fuel, zone, train_targets)
        eval_base, eval_curve_report = _build_base_for_zone(prices, weather, fuel, zone, eval_targets)
        train_by_zone[zone] = _attach_labels(train_base, prices, zone).dropna(subset=["price_eur_mwh"]).copy()
        eval_base["price_eur_mwh"] = np.nan
        eval_base["label_available_at_utc"] = pd.NaT
        eval_by_zone[zone] = eval_base
        curve_report.extend(train_curve_report[-3:])
        curve_report.extend(eval_curve_report)

    train_by_zone, eval_by_zone, base_impute_report = _base_impute(train_by_zone, eval_by_zone)
    train = pd.concat([train_by_zone[zone] for zone in ZONES], ignore_index=True)
    eval_df = pd.concat([eval_by_zone[zone] for zone in ZONES], ignore_index=True)

    train, eval_df, regime_thresholds = add_regime_features(train, eval_df)
    train, eval_df = add_transition_prior_features(train, eval_df)

    feature_cols = _feature_columns(train)
    train, eval_df, final_impute_report = _final_impute(train, eval_df, feature_cols)
    train = train.sort_values(["zone", "timestamp_utc"]).reset_index(drop=True)
    eval_df = eval_df.sort_values(["zone", "timestamp_utc"]).reset_index(drop=True)

    if train[feature_cols].isna().any().any():
        missing = train[feature_cols].isna().sum()
        raise ValueError(f"Training features still contain NaNs: {missing[missing > 0].to_dict()}")
    if eval_df[feature_cols].isna().any().any():
        missing = eval_df[feature_cols].isna().sum()
        raise ValueError(f"Eval features still contain NaNs: {missing[missing > 0].to_dict()}")
    assert_no_feature_availability_leak(train, "train_matrix")
    assert_no_feature_availability_leak(eval_df, "eval_matrix")

    train_split = {zone: train.loc[train["zone"] == zone].copy() for zone in ZONES}
    eval_split = {zone: eval_df.loc[eval_df["zone"] == zone].copy() for zone in ZONES}
    assert_same_feature_vocabulary(train_split, feature_cols)
    assert_same_feature_vocabulary(eval_split, feature_cols)

    monday_split = {zone: frame.loc[frame["is_monday"].astype(bool)].copy() for zone, frame in train_split.items()}
    report = {
        "smoke": smoke,
        "target_days": {"count": len(days), "min": days[0].isoformat(), "max": days[-1].isoformat()},
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "rows": {
            "train": {zone: int(len(train_split[zone])) for zone in ZONES},
            "mondays": {zone: int(len(monday_split[zone])) for zone in ZONES},
            "eval": {zone: int(len(eval_split[zone])) for zone in ZONES},
        },
        "base_impute_report": base_impute_report,
        "final_impute_report": final_impute_report,
        "regime_thresholds": regime_thresholds,
        "latest_known_curve_samples": curve_report,
        "weather_note": "Historical weather rows are Open-Meteo forecast-archive features. The cleaned file stores fetch availability, so the matrix records a weather_archive_assumption and does not use weather_available_at_utc as a training feature.",
        "electricity_maps_used": False,
    }
    return MatrixBuildResult(train_split, monday_split, eval_split, feature_cols, report)


def write_model_matrices(result: MatrixBuildResult, smoke: bool = False) -> dict[str, Path]:
    suffix = "_smoke" if smoke else ""
    outputs: dict[str, Path] = {}
    for zone in ZONES:
        key = "de_lu" if zone == "DE-LU" else "es"
        outputs[f"all_days_{key}"] = write_parquet_or_csv(result.train_by_zone[zone], DATA_DIR / f"model_matrix_all_days_{key}{suffix}.parquet")
        outputs[f"mondays_{key}"] = write_parquet_or_csv(result.monday_by_zone[zone], DATA_DIR / f"model_matrix_mondays_{key}{suffix}.parquet")
        outputs[f"eval_{key}"] = write_parquet_or_csv(result.eval_by_zone[zone], DATA_DIR / f"eval_features_{key}{suffix}.parquet")
    report_path = DATA_DIR / "metadata" / f"model_matrix_report{suffix}.json"
    outputs["report"] = write_json(report_path, result.report)
    return outputs


def write_phase0_reports() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "repo_audit.md").write_text(
        "# Repo Audit\n\n"
        "- Clean data, metadata, and constant fallback exist.\n"
        "- Modeling scripts 16-23, model modules, validation modules, notebook, and packaging were missing before implementation.\n"
        "- Current implementation preserves existing fallback outputs and writes new artifacts through gated scripts.\n",
        encoding="utf-8",
    )
    (REPORTS_DIR / "phase0_plan_alignment.md").write_text(
        "# Phase 0 Plan Alignment\n\n"
        "- Constants now include scoring q, quantile grids, timestamp modes, and output directories.\n"
        "- Submission validation supports UTC-equivalent, statement CEST, and sample-offset compatibility modes.\n"
        "- Final modeling continues to exclude Electricity Maps by checks and packaging allowlists.\n",
        encoding="utf-8",
    )
