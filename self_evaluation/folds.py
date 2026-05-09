from __future__ import annotations

from pathlib import Path

import pandas as pd

from self_evaluation.config import (
    OFFICIAL_TARGET_START_UTC,
    WEATHER_MODES,
    ZONES,
    run_folds_dir,
    run_windows_dir,
)
from self_evaluation.features import (
    assert_no_labels_in_features,
    assert_same_feature_vocabulary_by_zone,
    filter_feature_columns,
    no_electricity_maps_columns,
)
from self_evaluation.io import load_all_matrices, load_feature_columns, read_json, write_json


def build_fold_datasets(run_id: str, weather_modes: tuple[str, ...] = WEATHER_MODES, smoke: bool = False) -> pd.DataFrame:
    windows_path = run_windows_dir(run_id) / "self_eval_windows.parquet"
    if not windows_path.exists():
        raise FileNotFoundError(f"Window file not found: {windows_path}. Run 01_select_eval_windows first.")
    windows = pd.read_parquet(windows_path)
    if smoke and "use_in_smoke" in windows.columns:
        windows = windows.loc[windows["use_in_smoke"].astype(bool)].copy()
    matrices = load_all_matrices(smoke=smoke)
    base_features = load_feature_columns(smoke=smoke)

    index_rows = []
    for weather_mode in weather_modes:
        mode_features = filter_feature_columns(base_features, weather_mode)
        assert_no_labels_in_features(mode_features)
        assert_same_feature_vocabulary_by_zone(matrices, [col for col in mode_features if col in matrices[ZONES[0]].columns])
        mode_dir = run_folds_dir(run_id) / weather_mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            mode_dir / "feature_vocabulary.json",
            {
                "run_id": run_id,
                "weather_mode": weather_mode,
                "feature_columns": mode_features,
                "feature_count": len(mode_features),
                "policy": _weather_policy_text(weather_mode),
            },
        )
        for _, window in windows.iterrows():
            for zone in ZONES:
                row = _build_single_fold(run_id, weather_mode, mode_features, matrices[zone], window, zone)
                index_rows.append(row)
    fold_index = pd.DataFrame(index_rows)
    index_path = run_folds_dir(run_id) / "fold_index.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    fold_index.to_csv(index_path, index=False)
    write_json(
        run_folds_dir(run_id) / "fold_build_report.json",
        {
            "run_id": run_id,
            "smoke": smoke,
            "weather_modes": list(weather_modes),
            "fold_count": int(len(fold_index)),
            "leakage_check_failures": int((~fold_index["leakage_check_pass"].astype(bool)).sum()) if not fold_index.empty else 0,
            "outputs": {"fold_index": str(index_path)},
        },
    )
    return fold_index


def _build_single_fold(run_id: str, weather_mode: str, feature_cols: list[str], source_df: pd.DataFrame, window: pd.Series, zone: str) -> dict:
    target_start = pd.Timestamp(window["target_start_utc"])
    as_of = pd.Timestamp(window["simulated_as_of_utc"])
    window_id = str(window["window_id"])
    fold_id = f"{weather_mode}__{window_id}__{zone.lower().replace('-', '_')}"
    fold_dir = run_folds_dir(run_id) / weather_mode / window_id / zone.lower().replace("-", "_")
    fold_dir.mkdir(parents=True, exist_ok=True)

    df = source_df.copy()
    label_available = pd.to_datetime(df.get("label_available_at_utc"), utc=True, errors="coerce")
    train_mask = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce").lt(as_of)
    if "label_available_at_utc" in df.columns:
        train_mask &= label_available.le(as_of)
    train_mask &= pd.to_numeric(df["price_eur_mwh"], errors="coerce").notna()
    valid_mask = pd.to_datetime(df["target_day_utc"], utc=True, errors="coerce").eq(target_start)
    valid_mask &= pd.to_numeric(df["price_eur_mwh"], errors="coerce").notna()

    train = _prepare_fold_frame(df.loc[train_mask], feature_cols, as_of, window, fold_id, weather_mode)
    valid = _prepare_fold_frame(df.loc[valid_mask], feature_cols, as_of, window, fold_id, weather_mode)

    train_path = fold_dir / "train.parquet"
    valid_path = fold_dir / "valid.parquet"
    metadata_path = fold_dir / "metadata.json"
    train.to_parquet(train_path, index=False)
    valid.to_parquet(valid_path, index=False)

    checks = _leakage_checks(train, valid, feature_cols, target_start, as_of, weather_mode, fold_dir)
    metadata = {
        "run_id": run_id,
        "fold_id": fold_id,
        "weather_mode": weather_mode,
        "weather_policy": _weather_policy_text(weather_mode),
        "window_id": window_id,
        "window_set": str(window["window_set"]),
        "diagnostic": bool(window["diagnostic"]),
        "zone": zone,
        "target_start_utc": str(target_start),
        "simulated_as_of_utc": str(as_of),
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "feature_count": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "leakage_checks": checks,
        "leakage_check_pass": bool(all(checks.values())),
        "paths": {"train": str(train_path), "valid": str(valid_path), "metadata": str(metadata_path)},
    }
    write_json(metadata_path, metadata)
    return {
        "run_id": run_id,
        "fold_id": fold_id,
        "weather_mode": weather_mode,
        "window_id": window_id,
        "window_set": str(window["window_set"]),
        "diagnostic": bool(window["diagnostic"]),
        "zone": zone,
        "target_start_utc": str(target_start),
        "simulated_as_of_utc": str(as_of),
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "feature_count": int(len(feature_cols)),
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "metadata_path": str(metadata_path),
        "leakage_check_pass": bool(all(checks.values())),
    }


def _prepare_fold_frame(df: pd.DataFrame, feature_cols: list[str], as_of: pd.Timestamp, window: pd.Series, fold_id: str, weather_mode: str) -> pd.DataFrame:
    metadata_cols = [
        "timestamp_utc",
        "timestamp_local",
        "hour_utc",
        "hour_local",
        "local_date",
        "zone",
        "target_day_utc",
        "simulated_as_of_utc",
        "price_eur_mwh",
        "target_delta",
        "label_available_at_utc",
        "is_morning_ramp",
        "is_solar_noon",
        "is_evening_ramp",
        "is_low_residual_load_regime",
        "is_high_residual_load_regime",
        "is_high_wind_regime",
        "is_high_solar_regime",
        "is_negative_price_risk_regime",
        "is_recent_high_volatility",
    ]
    if weather_mode == "strict_no_weather":
        from self_evaluation.features import is_weather_column

        metadata_cols = [col for col in metadata_cols if not is_weather_column(col)]
    cols = []
    for col in metadata_cols + feature_cols:
        if col in df.columns and col not in cols:
            cols.append(col)
    out = df.loc[:, cols].copy()
    if "source_simulated_as_of_utc" not in out.columns and "simulated_as_of_utc" in out.columns:
        out["source_simulated_as_of_utc"] = out["simulated_as_of_utc"]
    out["simulated_as_of_utc"] = as_of
    out["fold_simulated_as_of_utc"] = as_of
    out["target_start_utc"] = pd.Timestamp(window["target_start_utc"])
    out["fold_id"] = fold_id
    out["window_id"] = str(window["window_id"])
    out["window_set"] = str(window["window_set"])
    out["diagnostic"] = bool(window["diagnostic"])
    out["weather_availability_mode"] = weather_mode
    if "target_delta" not in out.columns and {"price_eur_mwh", "previous_known_curve_same_local_hour_price"} <= set(out.columns):
        out["target_delta"] = pd.to_numeric(out["price_eur_mwh"], errors="coerce") - pd.to_numeric(out["previous_known_curve_same_local_hour_price"], errors="coerce")
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def _leakage_checks(train: pd.DataFrame, valid: pd.DataFrame, feature_cols: list[str], target_start: pd.Timestamp, as_of: pd.Timestamp, weather_mode: str, fold_dir: Path) -> dict[str, bool]:
    train_ts = pd.to_datetime(train.get("timestamp_utc"), utc=True, errors="coerce")
    label_ts = pd.to_datetime(train.get("label_available_at_utc"), utc=True, errors="coerce") if "label_available_at_utc" in train.columns else pd.Series([], dtype="datetime64[ns, UTC]")
    valid_target = pd.to_datetime(valid.get("target_day_utc"), utc=True, errors="coerce")
    no_weather_features = True
    if weather_mode == "strict_no_weather":
        from self_evaluation.features import is_weather_column

        no_weather_features = not any(is_weather_column(col) for col in feature_cols)
    return {
        "official_target_date_excluded": bool(target_start != OFFICIAL_TARGET_START_UTC),
        "as_of_before_target_start": bool(as_of < target_start),
        "train_timestamps_before_as_of": bool(train.empty or train_ts.lt(as_of).all()),
        "train_labels_available_before_as_of": bool(train.empty or label_ts.le(as_of).fillna(True).all()),
        "validation_is_selected_24h": bool(len(valid) == 24 and valid_target.eq(target_start).all()),
        "labels_excluded_from_feature_columns": bool(not {"price_eur_mwh", "target_delta", "label_available_at_utc"} & set(feature_cols)),
        "no_electricity_maps_columns": bool(no_electricity_maps_columns(train) and no_electricity_maps_columns(valid)),
        "no_electricity_maps_paths": bool("electricity_maps" not in str(fold_dir).lower() and "electricity maps" not in str(fold_dir).lower()),
        "weather_mode_filter_applied": bool(no_weather_features),
    }


def _weather_policy_text(weather_mode: str) -> str:
    if weather_mode == "strict_no_weather":
        return "Weather, weather proxy/regime, and weather interaction feature columns are removed before scoring."
    if weather_mode == "weather_archive_assumption":
        return "Forecast-like weather features are retained and marked as relying on archived May 2026 weather availability."
    raise ValueError(f"Unknown weather mode {weather_mode!r}")
