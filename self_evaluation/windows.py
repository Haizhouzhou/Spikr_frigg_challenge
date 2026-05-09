from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from self_evaluation.config import OFFICIAL_TARGET_START_UTC, WINDOW_SETS, ZONES
from self_evaluation.features import filter_feature_columns, numeric_feature_columns
from self_evaluation.io import load_all_eval_features, load_all_matrices, load_feature_columns, write_json


@dataclass(frozen=True)
class WindowSelectionResult:
    windows: pd.DataFrame
    report: dict


def build_eval_windows(smoke: bool = False, max_windows: int | None = None) -> WindowSelectionResult:
    matrices = load_all_matrices(smoke=smoke)
    feature_cols = load_feature_columns(smoke=smoke)
    daily = _daily_candidates(matrices)
    daily = daily.loc[daily["target_start_utc"].ne(OFFICIAL_TARGET_START_UTC)].copy()
    daily = daily.loc[daily["simulated_as_of_utc"] < daily["target_start_utc"]].copy()
    if daily.empty:
        raise ValueError("No historical target days remain after causal window filtering")

    selected_parts = [
        _select_recent_spring_mondays(daily, smoke),
        _select_recent_mondays(daily, smoke),
        _select_all_spring_mondays(daily, smoke),
        _select_rolling_all_days(daily, smoke),
        _select_last_30_days(daily, smoke),
        _select_analog_windows(daily, matrices, feature_cols, smoke, "closest_weather_analogs_to_official_eval", "weather"),
        _select_analog_windows(daily, matrices, feature_cols, smoke, "closest_previous_curve_analogs_to_official_eval", "previous_curve"),
        _select_de_lu_negative_price_risk_windows(daily, smoke),
        _select_es_solar_midday_stress_windows(daily, smoke),
        _select_es_evening_ramp_stress_windows(daily, smoke),
        _select_stress_low_price(daily, smoke),
        _select_stress_high_price(daily, smoke),
        _select_stress_high_volatility(daily, smoke),
    ]
    windows = pd.concat([part for part in selected_parts if not part.empty], ignore_index=True)
    windows = windows.drop_duplicates(["window_set", "target_start_utc"]).copy()
    windows["target_date"] = pd.to_datetime(windows["target_start_utc"], utc=True).dt.strftime("%Y-%m-%d")
    windows["window_id"] = windows["window_set"] + "__" + windows["target_date"]
    windows["official_target_label_used"] = False
    windows["selection_source"] = np.where(
        windows["selection_uses_actual_price"],
        "historical actual labels for diagnostic stress selection",
        "historical timestamps/features only",
    )
    windows = windows.sort_values(["diagnostic", "selection_priority", "target_start_utc", "window_set"]).reset_index(drop=True)
    windows["selection_rank"] = np.arange(1, len(windows) + 1)
    if smoke or max_windows is not None:
        windows["use_in_smoke"] = _limited_selection_mask(windows, max_windows or 3)
    else:
        windows["use_in_smoke"] = True

    report = {
        "smoke": smoke,
        "historical_candidate_days": int(len(daily)),
        "window_count": int(len(windows)),
        "window_sets_requested": list(WINDOW_SETS),
        "window_sets_present": sorted(windows["window_set"].unique().tolist()),
        "official_target_start_utc_excluded": str(OFFICIAL_TARGET_START_UTC),
        "causal_rule": "simulated_as_of_utc < target_start_utc",
        "analog_selection_uses_official_target_labels": False,
        "diagnostic_stress_sets_use_historical_actual_prices": True,
        "max_windows": max_windows,
        "selected_window_count_for_run": int(windows["use_in_smoke"].sum()) if (smoke or max_windows is not None) else int(len(windows)),
    }
    return WindowSelectionResult(windows=windows, report=report)


def write_eval_windows(run_dir: Path, result: WindowSelectionResult) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = run_dir / "self_eval_windows.parquet"
    csv_path = run_dir / "self_eval_windows.csv"
    report_path = run_dir / "window_selection_report.json"
    result.windows.to_parquet(parquet_path, index=False)
    result.windows.to_csv(csv_path, index=False)
    write_json(report_path, result.report)
    return {"parquet": str(parquet_path), "csv": str(csv_path), "report": str(report_path)}


def _daily_candidates(matrices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for zone, df in matrices.items():
        work = df.copy()
        work["target_start_utc"] = pd.to_datetime(work["target_day_utc"], utc=True, errors="coerce")
        grouped = work.groupby("target_start_utc", dropna=False)
        zone_daily = grouped.agg(
            simulated_as_of_utc=("simulated_as_of_utc", "max"),
            row_count=("timestamp_utc", "count"),
            month=("month", "max"),
            is_monday=("is_monday", "max"),
            high_solar_hours=("is_high_solar_regime", "sum"),
            evening_ramp_hours=("is_evening_ramp", "sum"),
            negative_price_risk_hours=("is_negative_price_risk_regime", "sum"),
            price_mean=("price_eur_mwh", "mean"),
            price_min=("price_eur_mwh", "min"),
            price_max=("price_eur_mwh", "max"),
            price_std=("price_eur_mwh", "std"),
        ).reset_index()
        zone_daily["zone"] = zone
        rows.append(zone_daily)
    combined = pd.concat(rows, ignore_index=True)
    de_lu_daily = combined.loc[combined["zone"].eq("DE-LU"), ["target_start_utc", "negative_price_risk_hours"]].rename(
        columns={"negative_price_risk_hours": "de_lu_negative_price_risk_hours"}
    )
    es_daily = combined.loc[combined["zone"].eq("ES"), ["target_start_utc", "high_solar_hours", "evening_ramp_hours"]].rename(
        columns={"high_solar_hours": "es_high_solar_hours", "evening_ramp_hours": "es_evening_ramp_hours"}
    )
    by_day = combined.groupby("target_start_utc", dropna=False).agg(
        simulated_as_of_utc=("simulated_as_of_utc", "max"),
        min_zone_row_count=("row_count", "min"),
        month=("month", "max"),
        is_monday=("is_monday", "max"),
        realized_price_mean=("price_mean", "mean"),
        realized_price_min=("price_min", "min"),
        realized_price_max=("price_max", "max"),
        realized_price_std_mean=("price_std", "mean"),
    )
    by_day = by_day.reset_index()
    by_day = by_day.merge(de_lu_daily, on="target_start_utc", how="left").merge(es_daily, on="target_start_utc", how="left")
    for col in ["de_lu_negative_price_risk_hours", "es_high_solar_hours", "es_evening_ramp_hours"]:
        by_day[col] = by_day[col].fillna(0.0)
    by_day["target_start_utc"] = pd.to_datetime(by_day["target_start_utc"], utc=True, errors="coerce")
    by_day["simulated_as_of_utc"] = pd.to_datetime(by_day["simulated_as_of_utc"], utc=True, errors="coerce")
    by_day["day_of_week_utc"] = by_day["target_start_utc"].dt.dayofweek
    by_day["price_range"] = by_day["realized_price_max"] - by_day["realized_price_min"]
    return by_day.dropna(subset=["target_start_utc", "simulated_as_of_utc"])


def _base_window_rows(frame: pd.DataFrame, window_set: str, diagnostic: bool, uses_actual: bool, priority: int) -> pd.DataFrame:
    out = frame.copy()
    out["window_set"] = window_set
    out["diagnostic"] = diagnostic
    out["selection_uses_actual_price"] = uses_actual
    out["selection_priority"] = priority
    return out


def _limit(smoke: bool, full_count: int, smoke_count: int = 1) -> int:
    return smoke_count if smoke else full_count


def _select_recent_spring_mondays(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    mask = daily["is_monday"].astype(bool) & daily["month"].isin([3, 4, 5])
    frame = daily.loc[mask].sort_values("target_start_utc", ascending=False).head(_limit(smoke, 16))
    return _base_window_rows(frame, "recent_spring_mondays", False, False, 10)


def _select_recent_mondays(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    cutoff = daily["target_start_utc"].max() - pd.Timedelta(days=180)
    frame = daily.loc[daily["is_monday"].astype(bool) & daily["target_start_utc"].ge(cutoff)].sort_values("target_start_utc", ascending=False).head(_limit(smoke, 16))
    return _base_window_rows(frame, "recent_mondays", False, False, 20)


def _select_all_spring_mondays(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    mask = daily["is_monday"].astype(bool) & daily["month"].isin([3, 4, 5])
    frame = daily.loc[mask].sort_values("target_start_utc", ascending=False).head(_limit(smoke, 30))
    return _base_window_rows(frame, "all_spring_mondays", False, False, 30)


def _select_rolling_all_days(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    cutoff = daily["target_start_utc"].max() - pd.Timedelta(days=90)
    frame = daily.loc[daily["target_start_utc"].ge(cutoff)].sort_values("target_start_utc", ascending=False).head(_limit(smoke, 30))
    return _base_window_rows(frame, "rolling_all_days", False, False, 40)


def _select_last_30_days(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    cutoff = daily["target_start_utc"].max() - pd.Timedelta(days=30)
    frame = daily.loc[daily["target_start_utc"].ge(cutoff)].sort_values("target_start_utc", ascending=False).head(_limit(smoke, 30))
    return _base_window_rows(frame, "last_30_days", False, False, 50)


def _select_stress_low_price(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    frame = daily.sort_values("realized_price_min", ascending=True).head(_limit(smoke, 10))
    return _base_window_rows(frame, "stress_low_price_actual_diagnostic", True, True, 90)


def _select_stress_high_price(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    frame = daily.sort_values("realized_price_max", ascending=False).head(_limit(smoke, 10))
    return _base_window_rows(frame, "stress_high_price_actual_diagnostic", True, True, 91)


def _select_stress_high_volatility(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    frame = daily.sort_values("price_range", ascending=False).head(_limit(smoke, 10))
    return _base_window_rows(frame, "stress_high_volatility_actual_diagnostic", True, True, 92)


def _select_de_lu_negative_price_risk_windows(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    frame = daily.sort_values(["de_lu_negative_price_risk_hours", "target_start_utc"], ascending=[False, False]).head(_limit(smoke, 12))
    return _base_window_rows(frame, "de_lu_negative_price_risk_windows", False, False, 60)


def _select_es_solar_midday_stress_windows(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    frame = daily.sort_values(["es_high_solar_hours", "target_start_utc"], ascending=[False, False]).head(_limit(smoke, 12))
    return _base_window_rows(frame, "es_solar_midday_stress_windows", False, False, 61)


def _select_es_evening_ramp_stress_windows(daily: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    frame = daily.sort_values(["es_evening_ramp_hours", "target_start_utc"], ascending=[False, False]).head(_limit(smoke, 12))
    return _base_window_rows(frame, "es_evening_ramp_stress_windows", False, False, 62)


def _select_analog_windows(
    daily: pd.DataFrame,
    matrices: dict[str, pd.DataFrame],
    feature_cols: list[str],
    smoke: bool,
    window_set: str,
    analog_kind: str,
) -> pd.DataFrame:
    eval_features = load_all_eval_features(smoke=smoke)
    allowed = filter_feature_columns(feature_cols, "weather_archive_assumption")
    if analog_kind == "weather":
        analog_features = [
            col
            for col in allowed
            if any(token in col for token in ["temperature", "wind", "shortwave", "cloud", "precipitation", "solar", "residual_load", "renewable"])
        ]
        priority = 5
    elif analog_kind == "previous_curve":
        analog_features = [col for col in allowed if col.startswith("previous_known_curve")]
        priority = 6
    else:
        raise ValueError(f"Unknown analog kind {analog_kind!r}")
    daily_feature_parts = []
    eval_feature_parts = []
    for zone in ZONES:
        hist = matrices[zone].copy()
        eval_df = eval_features[zone].copy()
        numeric_cols = numeric_feature_columns(hist, analog_features)
        numeric_cols = [col for col in numeric_cols if col in eval_df.columns and pd.api.types.is_numeric_dtype(eval_df[col])]
        if not numeric_cols:
            continue
        hist_daily = hist.groupby("target_day_utc")[numeric_cols].mean().reset_index().rename(columns={"target_day_utc": "target_start_utc"})
        hist_daily["zone"] = zone
        daily_feature_parts.append(hist_daily)
        eval_mean = eval_df[numeric_cols].mean(numeric_only=True).to_frame().T
        eval_mean["zone"] = zone
        eval_feature_parts.append(eval_mean)
    if not daily_feature_parts or not eval_feature_parts:
        frame = daily.sort_values("target_start_utc", ascending=False).head(_limit(smoke, 20))
        out = _base_window_rows(frame, window_set, False, False, priority)
        out["analog_distance"] = np.nan
        out["analog_kind"] = analog_kind
        return out

    hist_features = pd.concat(daily_feature_parts, ignore_index=True)
    eval_features_mean = pd.concat(eval_feature_parts, ignore_index=True)
    common_numeric = [
        col
        for col in hist_features.columns
        if col not in {"target_start_utc", "zone"} and col in eval_features_mean.columns and pd.api.types.is_numeric_dtype(hist_features[col])
    ]
    hist_wide = hist_features.groupby("target_start_utc")[common_numeric].mean()
    eval_vector = eval_features_mean[common_numeric].mean(numeric_only=True)
    med = hist_wide.median(numeric_only=True)
    scale = (hist_wide.quantile(0.75) - hist_wide.quantile(0.25)).replace(0, np.nan)
    scale = scale.fillna(hist_wide.std()).replace(0, 1.0).fillna(1.0)
    z = (hist_wide.fillna(med) - eval_vector.fillna(med)) / scale
    distance = np.sqrt(np.square(z).mean(axis=1)).rename("analog_distance").reset_index()
    ranked = daily.merge(distance, on="target_start_utc", how="left").sort_values(["analog_distance", "target_start_utc"])
    frame = ranked.head(_limit(smoke, 20))
    out = _base_window_rows(frame, window_set, False, False, priority)
    out["analog_kind"] = analog_kind
    return out


def _limited_selection_mask(windows: pd.DataFrame, max_windows: int) -> pd.Series:
    preferred = {
        "closest_weather_analogs_to_official_eval",
        "closest_previous_curve_analogs_to_official_eval",
        "recent_spring_mondays",
        "rolling_all_days",
    }
    target = pd.to_datetime(windows["target_start_utc"], utc=True, errors="coerce")
    trainable = target.gt(target.min() + pd.Timedelta(days=3))
    mask = windows["window_set"].isin(preferred) & trainable
    keep = list(windows.loc[mask].head(max_windows).index)
    if len(keep) < max_windows:
        fill = [idx for idx in windows.loc[trainable].index if idx not in keep]
        keep.extend(fill[: max_windows - len(keep)])
    keep_ids = keep
    out = pd.Series(False, index=windows.index)
    out.loc[keep_ids] = True
    return out
