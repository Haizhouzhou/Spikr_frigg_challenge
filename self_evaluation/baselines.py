from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.baselines import BASELINE_NAMES, predict_baseline, residual_interval

from self_evaluation.config import run_folds_dir, run_outputs_dir
from self_evaluation.io import bool_value, write_json
from self_evaluation.metrics import interval_row, metric_row


REGIME_COLUMNS = [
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


def run_baselines(run_id: str, smoke: bool = False, require_lightgbm: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_index_path = run_folds_dir(run_id) / "fold_index.csv"
    if not fold_index_path.exists():
        raise FileNotFoundError(f"Fold index not found: {fold_index_path}. Run 02_build_fold_datasets first.")
    fold_index = pd.read_csv(fold_index_path)
    out_dir = run_outputs_dir(run_id)
    pred_dir = out_dir / "predictions"
    table_dir = out_dir / "tables"
    pred_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    prediction_parts: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    valid_folds = fold_index.loc[fold_index["leakage_check_pass"].map(bool_value)].copy()
    for _, fold in valid_folds.iterrows():
        train = pd.read_parquet(fold["train_path"])
        valid = pd.read_parquet(fold["valid_path"])
        if train.empty or valid.empty:
            continue
        for baseline in BASELINE_NAMES:
            pred = predict_baseline(valid, baseline).astype(float)
            lo_resid, hi_resid = residual_interval(train, baseline, fold["zone"])
            p025 = np.minimum(pred + lo_resid, pred)
            p975 = np.maximum(pred + hi_resid, pred)
            pred_frame = _prediction_frame(fold, valid, baseline, pred, p025, p975, require_lightgbm=require_lightgbm)
            prediction_parts.append(pred_frame)
            metrics = {
                "run_id": run_id,
                "weather_mode": fold["weather_mode"],
                "window_id": fold["window_id"],
                "window_set": fold["window_set"],
                "diagnostic": bool_value(fold["diagnostic"]),
                "zone": fold["zone"],
                "model_family": "baseline",
                "model_name": baseline,
                "baseline": baseline,
                "interval_method": "residual_volatility",
                "leakage_check_pass": bool_value(fold["leakage_check_pass"]),
                "estimator_backend": "baseline_formula",
                "estimator_library": "src.models.baselines",
                "estimator_version": "local",
                "require_lightgbm": require_lightgbm,
                "feature_set": "",
                "q_star": np.nan,
            }
            metrics.update(metric_row(valid["price_eur_mwh"], pred))
            metrics.update(interval_row(valid["price_eur_mwh"], p025, pred, p975))
            metric_rows.append(metrics)

    predictions = pd.concat(prediction_parts, ignore_index=True) if prediction_parts else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows)
    pred_path = pred_dir / "baseline_fold_predictions.csv"
    metrics_path = table_dir / "baseline_fold_metrics.csv"
    predictions.to_csv(pred_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    write_json(
        out_dir / "baseline_report.json",
        {
            "run_id": run_id,
            "smoke": smoke,
            "status": "ok",
            "folds_scored": int(valid_folds["fold_id"].nunique()) if not valid_folds.empty else 0,
            "baseline_count": len(BASELINE_NAMES),
            "prediction_path": str(pred_path),
            "metrics_path": str(metrics_path),
        },
    )
    return predictions, metrics


def _prediction_frame(
    fold: pd.Series,
    valid: pd.DataFrame,
    baseline: str,
    pred: pd.Series,
    p025: pd.Series,
    p975: pd.Series,
    require_lightgbm: bool,
) -> pd.DataFrame:
    cols = ["timestamp_utc", "hour_utc", "hour_local", "price_eur_mwh"]
    cols += [col for col in REGIME_COLUMNS if col in valid.columns]
    out = valid[cols].copy()
    out = out.rename(columns={"price_eur_mwh": "actual"})
    out["run_id"] = fold["run_id"]
    out["weather_mode"] = fold["weather_mode"]
    out["window_id"] = fold["window_id"]
    out["window_set"] = fold["window_set"]
    out["diagnostic"] = bool_value(fold["diagnostic"])
    out["zone"] = fold["zone"]
    out["model_family"] = "baseline"
    out["model_name"] = baseline
    out["baseline"] = baseline
    out["estimator_backend"] = "baseline_formula"
    out["estimator_library"] = "src.models.baselines"
    out["estimator_version"] = "local"
    out["require_lightgbm"] = require_lightgbm
    out["feature_set"] = ""
    out["q_star"] = np.nan
    out["prediction"] = np.asarray(pred, dtype=float)
    out["p025"] = np.asarray(p025, dtype=float)
    out["p975"] = np.asarray(p975, dtype=float)
    out["interval_method"] = "residual_volatility"
    out["leakage_check_pass"] = bool_value(fold["leakage_check_pass"])
    return out
