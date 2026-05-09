from __future__ import annotations

from pathlib import Path

import pandas as pd

from self_evaluation.config import OFFICIAL_TARGET_START_UTC, WEATHER_MODES, run_folds_dir, run_windows_dir
from self_evaluation.features import filter_feature_columns, is_weather_column, selected_feature_columns
from self_evaluation.folds import build_fold_datasets
from self_evaluation.io import load_feature_columns, read_json
from self_evaluation.metrics import scoring_loss, shape_metrics_24h
from self_evaluation.windows import build_eval_windows, write_eval_windows


RUN_ID = "smoke"


def _ensure_smoke_windows() -> pd.DataFrame:
    path = run_windows_dir(RUN_ID) / "self_eval_windows.parquet"
    if not path.exists():
        result = build_eval_windows(smoke=True)
        write_eval_windows(run_windows_dir(RUN_ID), result)
    return pd.read_parquet(path)


def _ensure_smoke_folds() -> pd.DataFrame:
    _ensure_smoke_windows()
    path = run_folds_dir(RUN_ID) / "fold_index.csv"
    if not path.exists():
        build_fold_datasets(RUN_ID, weather_modes=WEATHER_MODES, smoke=True)
    return pd.read_csv(path)


def test_official_target_date_excluded_from_windows() -> None:
    windows = _ensure_smoke_windows()
    target = pd.to_datetime(windows["target_start_utc"], utc=True)
    assert not target.eq(OFFICIAL_TARGET_START_UTC).any()


def test_simulated_as_of_before_target_start() -> None:
    windows = _ensure_smoke_windows()
    as_of = pd.to_datetime(windows["simulated_as_of_utc"], utc=True)
    target = pd.to_datetime(windows["target_start_utc"], utc=True)
    assert as_of.lt(target).all()


def test_train_rows_are_before_fold_as_of() -> None:
    fold_index = _ensure_smoke_folds()
    for _, fold in fold_index.iterrows():
        train = pd.read_parquet(fold["train_path"], columns=["timestamp_utc", "simulated_as_of_utc"])
        assert pd.to_datetime(train["timestamp_utc"], utc=True).lt(pd.to_datetime(train["simulated_as_of_utc"], utc=True)).all()


def test_no_electricity_maps_in_fold_data_columns_or_paths() -> None:
    fold_index = _ensure_smoke_folds()
    for _, fold in fold_index.iterrows():
        assert "electricity_maps" not in fold["train_path"].lower()
        assert "electricity_maps" not in fold["valid_path"].lower()
        train_cols = pd.read_parquet(fold["train_path"]).columns
        valid_cols = pd.read_parquet(fold["valid_path"]).columns
        assert not any("electricity_maps" in col.lower() or "electricity maps" in col.lower() for col in train_cols)
        assert not any("electricity_maps" in col.lower() or "electricity maps" in col.lower() for col in valid_cols)


def test_same_feature_vocabulary_across_zones_per_weather_mode() -> None:
    fold_index = _ensure_smoke_folds()
    for weather_mode in WEATHER_MODES:
        rows = fold_index.loc[fold_index["weather_mode"].eq(weather_mode)]
        by_zone: dict[str, list[str]] = {}
        for _, fold in rows.iterrows():
            metadata = read_json(Path(fold["metadata_path"]))
            by_zone.setdefault(fold["zone"], metadata["feature_columns"])
        assert set(by_zone) == {"DE-LU", "ES"}
        assert by_zone["DE-LU"] == by_zone["ES"]


def test_weather_mode_documentation_and_filtering() -> None:
    all_features = load_feature_columns(smoke=True)
    strict = filter_feature_columns(all_features, "strict_no_weather")
    archive = filter_feature_columns(all_features, "weather_archive_assumption")
    assert not any(is_weather_column(col) for col in strict)
    assert any(is_weather_column(col) for col in archive)
    fold_index = _ensure_smoke_folds()
    metadata = read_json(Path(fold_index.iloc[0]["metadata_path"]))
    assert "weather_policy" in metadata
    assert metadata["weather_mode"] in WEATHER_MODES


def test_q045_overprediction_penalty_is_stronger() -> None:
    y = [100.0]
    over = scoring_loss(y, [110.0], q=0.45)
    under = scoring_loss(y, [90.0], q=0.45)
    assert over == 5.5
    assert under == 4.5
    assert over > under


def test_labels_excluded_from_selected_feature_columns() -> None:
    all_features = load_feature_columns(smoke=True) + ["price_eur_mwh", "target_delta", "label_available_at_utc"]
    mode_features = filter_feature_columns(all_features, "weather_archive_assumption")
    selected = selected_feature_columns(mode_features, "F5")
    assert "price_eur_mwh" not in selected
    assert "target_delta" not in selected
    assert "label_available_at_utc" not in selected


def test_shape_metrics_on_synthetic_24h_data() -> None:
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC"),
            "prediction": list(range(24)),
        }
    )
    metrics = shape_metrics_24h(df, "prediction")
    assert metrics["row_count"] == 24
    assert metrics["min_value"] == 0
    assert metrics["max_value"] == 23
    assert metrics["peak_to_trough"] == 23
    assert metrics["morning_ramp"] > 0
