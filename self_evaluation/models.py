from __future__ import annotations

import os
import pickle
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.models.lgbm_quantile import fit_quantile_model, lightgbm_available, predict_price, save_model

from self_evaluation.baselines import REGIME_COLUMNS
from self_evaluation.config import SELECTED_CONFIGS, run_folds_dir, run_outputs_dir
from self_evaluation.features import assert_no_labels_in_features, selected_feature_columns
from self_evaluation.io import bool_value, read_json, write_json
from self_evaluation.metrics import interval_row, metric_row


def run_selected_lgbm_retraining(
    run_id: str,
    smoke: bool = False,
    include_tails: bool | None = None,
    require_lightgbm: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    include_tails = (not smoke) if include_tails is None else include_tails
    fold_index_path = run_folds_dir(run_id) / "fold_index.csv"
    if not fold_index_path.exists():
        raise FileNotFoundError(f"Fold index not found: {fold_index_path}. Run 02_build_fold_datasets first.")
    lgbm_available = lightgbm_available()
    if require_lightgbm and not lgbm_available:
        raise RuntimeError("Real LightGBM self-evaluation was required, but lightgbm could not be imported. Aborting before writing model results.")
    if not smoke and not lgbm_available:
        raise RuntimeError("LightGBM is unavailable. sklearn fallback is allowed only for smoke runs unless --require-lightgbm is satisfied.")
    estimator_backend = "lightgbm" if lgbm_available else "sklearn_quantile_fallback"
    backend_meta = _backend_metadata(estimator_backend, require_lightgbm=require_lightgbm)

    out_dir = run_outputs_dir(run_id)
    pred_dir = out_dir / "predictions"
    table_dir = out_dir / "tables"
    model_dir = out_dir / "models" / "lgbm_selected_retrain"
    pred_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    feature_importance_path = table_dir / "lgbm_feature_importance.csv"
    if feature_importance_path.exists():
        feature_importance_path.unlink()

    fold_index = pd.read_csv(fold_index_path)
    valid_folds = fold_index.loc[fold_index["leakage_check_pass"].map(bool_value)].copy()
    prediction_parts: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    n_estimators = 25 if smoke else 500
    n_jobs = 1 if smoke else max(1, min(os.cpu_count() or 1, 16))

    for _, fold in valid_folds.iterrows():
        config = SELECTED_CONFIGS[fold["zone"]]
        metadata = read_json(Path(fold["metadata_path"]))
        mode_features = list(metadata["feature_columns"])
        feature_cols = selected_feature_columns(mode_features, config.feature_set)
        assert_no_labels_in_features(feature_cols)
        train = pd.read_parquet(fold["train_path"])
        valid = pd.read_parquet(fold["valid_path"])
        train = train.loc[pd.to_numeric(train["target_delta"], errors="coerce").notna()].copy()
        valid = valid.loc[pd.to_numeric(valid["target_delta"], errors="coerce").notna()].copy()
        if train.empty or valid.empty or not feature_cols:
            diagnostic_rows.append(_skipped_diagnostic(run_id, fold, config, len(feature_cols), "empty_train_or_valid_or_features"))
            continue

        fit = _fit_quantile_backend(
            train,
            feature_cols,
            config.quantile,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            backend=estimator_backend,
        )
        pred = _predict_price_backend(fit.model, valid, feature_cols, estimator_backend)
        suffix = ".txt" if estimator_backend == "lightgbm" else ".pkl"
        model_path = model_dir / f"{fold['fold_id']}__{config.model_name}{suffix}"
        _save_backend_model(fit.model, model_path, estimator_backend)

        interval_method = "residual_fallback"
        p025, p975 = _residual_fallback_interval(fit.model, train, valid, feature_cols, pred, estimator_backend)
        tail_paths: dict[str, str] = {}
        if include_tails:
            try:
                tail_estimators = max(80, n_estimators // 2)
                fit_lo = _fit_quantile_backend(train, feature_cols, 0.025, n_estimators=tail_estimators, n_jobs=n_jobs, backend=estimator_backend)
                fit_hi = _fit_quantile_backend(train, feature_cols, 0.975, n_estimators=tail_estimators, n_jobs=n_jobs, backend=estimator_backend)
                p025 = np.minimum(_predict_price_backend(fit_lo.model, valid, feature_cols, estimator_backend), pred)
                p975 = np.maximum(_predict_price_backend(fit_hi.model, valid, feature_cols, estimator_backend), pred)
                lo_path = model_dir / f"{fold['fold_id']}__{config.model_name}__q0_025{suffix}"
                hi_path = model_dir / f"{fold['fold_id']}__{config.model_name}__q0_975{suffix}"
                _save_backend_model(fit_lo.model, lo_path, estimator_backend)
                _save_backend_model(fit_hi.model, hi_path, estimator_backend)
                tail_paths = {"q0.025": str(lo_path), "q0.975": str(hi_path)}
                interval_method = "tail_quantile_retrain"
            except Exception as exc:  # pragma: no cover - fallback is the important runtime behavior.
                diagnostic_rows.append(_skipped_diagnostic(run_id, fold, config, len(feature_cols), f"tail_retrain_failed:{exc}"))

        pred_frame = _prediction_frame(fold, valid, config, pred, p025, p975, interval_method, backend_meta)
        prediction_parts.append(pred_frame)
        metrics = {
            "run_id": run_id,
            "weather_mode": fold["weather_mode"],
            "window_id": fold["window_id"],
            "window_set": fold["window_set"],
            "diagnostic": bool_value(fold["diagnostic"]),
            "zone": fold["zone"],
            "model_family": "lgbm_delta_retrained",
            "model_name": config.model_name,
            "feature_set": config.feature_set,
            "quantile": config.quantile,
            "q_star": config.quantile,
            "feature_count": len(feature_cols),
            "interval_method": interval_method,
            "leakage_check_pass": bool_value(fold["leakage_check_pass"]),
            **backend_meta,
        }
        metrics.update(metric_row(valid["price_eur_mwh"], pred))
        metrics.update(interval_row(valid["price_eur_mwh"], p025, pred, p975))
        metric_rows.append(metrics)
        diagnostic_rows.append(
            {
                "run_id": run_id,
                "weather_mode": fold["weather_mode"],
                "window_id": fold["window_id"],
                "zone": fold["zone"],
                "model_name": config.model_name,
                "feature_set": config.feature_set,
                "quantile": config.quantile,
                "q_star": config.quantile,
                "feature_count": len(feature_cols),
                "train_rows": int(len(train)),
                "valid_rows": int(len(valid)),
                "n_estimators": n_estimators,
                "n_jobs": n_jobs,
                "best_iteration": fit.best_iteration,
                "model_path": str(model_path),
                "tail_model_paths": tail_paths,
                "interval_method": interval_method,
                **backend_meta,
                "status": "ok",
            }
        )
        _write_feature_importance(table_dir, fold, config.model_name, feature_cols, fit.model)

    predictions = pd.concat(prediction_parts, ignore_index=True) if prediction_parts else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    pred_path = pred_dir / "lgbm_selected_fold_predictions.csv"
    metrics_path = table_dir / "lgbm_selected_fold_metrics.csv"
    diagnostics_path = table_dir / "lgbm_retrain_diagnostics.csv"
    predictions.to_csv(pred_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)
    write_json(
        out_dir / "lgbm_retrain_report.json",
        {
            "run_id": run_id,
            "smoke": smoke,
            "status": "ok",
            **backend_meta,
            "lightgbm_available": estimator_backend == "lightgbm",
            "fallback_note": None
            if estimator_backend == "lightgbm"
            else "LightGBM was not importable in this Python environment; smoke/local retraining used sklearn GradientBoostingRegressor with quantile loss.",
            "folds_scored": int(metrics["window_id"].nunique()) if not metrics.empty else 0,
            "include_tails": include_tails,
            "prediction_path": str(pred_path),
            "metrics_path": str(metrics_path),
            "diagnostics_path": str(diagnostics_path),
        },
    )
    return predictions, metrics


def _residual_fallback_interval(
    model: object,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    feature_cols: list[str],
    pred_valid: np.ndarray,
    backend: str,
) -> tuple[np.ndarray, np.ndarray]:
    if len(train) < 24:
        return np.asarray(pred_valid) - 50.0, np.asarray(pred_valid) + 70.0
    pred_train = _predict_price_backend(model, train, feature_cols, backend)
    residual = pd.to_numeric(train["price_eur_mwh"], errors="coerce").to_numpy(dtype=float) - pred_train
    residual = residual[np.isfinite(residual)]
    if len(residual) < 24:
        return np.asarray(pred_valid) - 50.0, np.asarray(pred_valid) + 70.0
    lo = float(np.quantile(residual, 0.025))
    hi = float(np.quantile(residual, 0.975))
    p025 = np.minimum(np.asarray(pred_valid) + lo, np.asarray(pred_valid))
    p975 = np.maximum(np.asarray(pred_valid) + hi, np.asarray(pred_valid))
    return p025, p975


def _backend_metadata(estimator_backend: str, require_lightgbm: bool) -> dict[str, object]:
    if estimator_backend == "lightgbm":
        try:
            import lightgbm as lgb

            version = getattr(lgb, "__version__", "unknown")
        except Exception:
            version = "unavailable"
        return {
            "estimator_backend": "lightgbm",
            "estimator_library": "lightgbm",
            "estimator_version": version,
            "require_lightgbm": require_lightgbm,
        }
    try:
        version = metadata.version("scikit-learn")
    except Exception:
        version = "unknown"
    return {
        "estimator_backend": "sklearn_quantile_fallback",
        "estimator_library": "sklearn.ensemble.GradientBoostingRegressor",
        "estimator_version": version,
        "require_lightgbm": require_lightgbm,
    }


def _fit_quantile_backend(
    train: pd.DataFrame,
    feature_cols: list[str],
    q: float,
    n_estimators: int,
    n_jobs: int,
    backend: str,
) -> SimpleNamespace:
    if backend == "lightgbm":
        fit = fit_quantile_model(
            train,
            pd.DataFrame(),
            feature_cols,
            q,
            target="delta",
            n_estimators=n_estimators,
            n_jobs=n_jobs,
        )
        return SimpleNamespace(model=fit.model, best_iteration=fit.best_iteration)
    from sklearn.ensemble import GradientBoostingRegressor

    model = GradientBoostingRegressor(
        loss="quantile",
        alpha=q,
        learning_rate=0.04,
        n_estimators=n_estimators,
        max_depth=4,
        min_samples_leaf=10,
        subsample=0.9,
        random_state=20260509,
    )
    model.fit(train[feature_cols], train["target_delta"])
    return SimpleNamespace(model=model, best_iteration=getattr(model, "n_iter_", None))


def _predict_price_backend(model: object, df: pd.DataFrame, feature_cols: list[str], backend: str) -> np.ndarray:
    if backend == "lightgbm":
        return predict_price(model, df, feature_cols, target="delta")
    pred_delta = np.asarray(model.predict(df[feature_cols]), dtype=float)
    prev = pd.to_numeric(df["previous_known_curve_same_local_hour_price"], errors="coerce").to_numpy(dtype=float)
    return prev + pred_delta


def _save_backend_model(model: object, path: Path, backend: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "lightgbm":
        save_model(model, path)
        return
    with path.open("wb") as handle:
        pickle.dump(model, handle)


def _prediction_frame(
    fold: pd.Series,
    valid: pd.DataFrame,
    config,
    pred: np.ndarray,
    p025: np.ndarray,
    p975: np.ndarray,
    interval_method: str,
    backend_meta: dict[str, object],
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
    out["model_family"] = "lgbm_delta_retrained"
    out["model_name"] = config.model_name
    out["feature_set"] = config.feature_set
    out["q_star"] = config.quantile
    for key, value in backend_meta.items():
        out[key] = value
    out["prediction"] = np.asarray(pred, dtype=float)
    out["p025"] = np.asarray(p025, dtype=float)
    out["p975"] = np.asarray(p975, dtype=float)
    out["interval_method"] = interval_method
    out["leakage_check_pass"] = bool_value(fold["leakage_check_pass"])
    return out


def _skipped_diagnostic(run_id: str, fold: pd.Series, config, feature_count: int, reason: str) -> dict:
    return {
        "run_id": run_id,
        "weather_mode": fold["weather_mode"],
        "window_id": fold["window_id"],
        "zone": fold["zone"],
        "model_name": config.model_name,
        "feature_set": config.feature_set,
        "quantile": config.quantile,
        "q_star": config.quantile,
        "feature_count": feature_count,
        "train_rows": int(fold.get("train_rows", 0)),
        "valid_rows": int(fold.get("valid_rows", 0)),
        "estimator_backend": "not_run",
        "estimator_library": "not_run",
        "estimator_version": "not_run",
        "require_lightgbm": False,
        "status": "skipped",
        "reason": reason,
    }


def _write_feature_importance(table_dir: Path, fold: pd.Series, model_name: str, feature_cols: list[str], model: object) -> None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return
    out = pd.DataFrame(
        {
            "run_id": fold["run_id"],
            "weather_mode": fold["weather_mode"],
            "window_id": fold["window_id"],
            "zone": fold["zone"],
            "model_name": model_name,
            "feature": feature_cols,
            "importance": np.asarray(importances, dtype=float),
        }
    )
    path = table_dir / "lgbm_feature_importance.csv"
    if path.exists() and path.stat().st_size:
        out.to_csv(path, mode="a", header=False, index=False)
    else:
        out.to_csv(path, index=False)
