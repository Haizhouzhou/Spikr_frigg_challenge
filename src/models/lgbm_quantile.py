from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_SETS = {
    "F0": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_"],
    "F1": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_", "previous_known_curve"],
    "F2": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_", "previous_known_curve", "prevcurve_to_target_delta_prior"],
    "F3": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_", "previous_known_curve", "prevcurve_to_target_delta_prior", "temperature_", "wind_speed_", "shortwave_", "cloud_", "precipitation"],
    "F4": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_", "previous_known_curve", "prevcurve_to_target_delta_prior", "temperature_", "wind_", "shortwave_", "cloud_", "precipitation", "solar_", "load_", "residual_", "renewable_"],
    "F5": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_", "previous_known_curve", "prevcurve_to_target_delta_prior", "temperature_", "wind_", "shortwave_", "cloud_", "precipitation", "solar_", "load_", "residual_", "renewable_", "gas_", "regional_gas"],
    "F6": ["hour_", "day_of_week", "is_", "month", "price_lag_", "rolling_", "previous_known_curve", "prevcurve_to_target_delta_prior", "temperature_", "wind_", "shortwave_", "cloud_", "precipitation", "solar_", "load_", "residual_", "renewable_", "gas_", "regional_gas", "scarcity", "cannibalization", "_x_"],
}


@dataclass
class LGBMFitResult:
    model: object
    feature_cols: list[str]
    best_iteration: int | None


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401

        return True
    except Exception:
        return False


def feature_columns_for_set(all_features: list[str], feature_set: str) -> list[str]:
    prefixes = FEATURE_SETS[feature_set]
    cols = [col for col in all_features if any(col.startswith(prefix) or prefix in col for prefix in prefixes)]
    return [col for col in cols if col not in {"price_eur_mwh", "target_delta"}]


def fit_quantile_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: list[str],
    q: float,
    target: str = "delta",
    n_estimators: int = 800,
    n_jobs: int = 1,
) -> LGBMFitResult:
    from lightgbm import LGBMRegressor

    y_col = "target_delta" if target == "delta" else "price_eur_mwh"
    params = {
        "objective": "quantile",
        "alpha": q,
        "num_leaves": 31,
        "learning_rate": 0.04,
        "n_estimators": n_estimators,
        "min_child_samples": 30,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 20260509,
        "n_jobs": n_jobs,
        "verbosity": -1,
    }
    model = LGBMRegressor(**params)
    fit_kwargs = {}
    if not valid_df.empty:
        fit_kwargs["eval_set"] = [(valid_df[feature_cols], valid_df[y_col])]
        fit_kwargs["eval_metric"] = "quantile"
    model.fit(train_df[feature_cols], train_df[y_col], **fit_kwargs)
    best_iteration = getattr(model, "best_iteration_", None)
    return LGBMFitResult(model=model, feature_cols=feature_cols, best_iteration=best_iteration)


def predict_price(model: object, df: pd.DataFrame, feature_cols: list[str], target: str = "delta") -> np.ndarray:
    pred = np.asarray(model.predict(df[feature_cols]), dtype=float)
    if target == "delta":
        return np.asarray(pd.to_numeric(df["previous_known_curve_same_local_hour_price"], errors="coerce"), dtype=float) + pred
    return pred


def save_model(model: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster = getattr(model, "booster_", None)
    if booster is not None:
        booster.save_model(str(path))
    else:
        raise ValueError("Cannot save LightGBM model without booster_")
