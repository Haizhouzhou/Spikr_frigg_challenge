from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE_NAMES = [
    "B0_168h_seasonal_naive",
    "B1_latest_known_curve",
    "B2_4w_transition_prior",
    "B3_12w_transition_prior",
    "B4_robust_blended_transition_prior",
    "B5_same_weekday_rolling_profile",
]


def predict_baseline(df: pd.DataFrame, baseline_name: str) -> pd.Series:
    prev = pd.to_numeric(df["previous_known_curve_same_local_hour_price"], errors="coerce")
    if baseline_name == "B0_168h_seasonal_naive":
        pred = pd.to_numeric(df["price_lag_168h"], errors="coerce")
    elif baseline_name == "B1_latest_known_curve":
        pred = prev
    elif baseline_name == "B2_4w_transition_prior":
        pred = prev + pd.to_numeric(df["prevcurve_to_target_delta_prior_h_4w_median"], errors="coerce")
    elif baseline_name == "B3_12w_transition_prior":
        pred = prev + pd.to_numeric(df["prevcurve_to_target_delta_prior_h_12w_median"], errors="coerce")
    elif baseline_name == "B4_robust_blended_transition_prior":
        pred = prev + 0.5 * pd.to_numeric(df["prevcurve_to_target_delta_prior_h_4w_median"], errors="coerce") + 0.5 * pd.to_numeric(
            df["prevcurve_to_target_delta_prior_h_12w_median"], errors="coerce"
        )
    elif baseline_name == "B5_same_weekday_rolling_profile":
        pred = pd.to_numeric(df["rolling_last_4_same_weekday_mean"], errors="coerce")
    else:
        raise ValueError(f"Unknown baseline {baseline_name}")
    fallback = prev.fillna(pd.to_numeric(df.get("rolling_7d_mean"), errors="coerce")).fillna(pd.to_numeric(df.get("rolling_28d_mean"), errors="coerce"))
    return pred.fillna(fallback).fillna(float(fallback.median()) if fallback.notna().any() else 70.0)


def all_baseline_predictions(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["zone", "timestamp_utc", "price_eur_mwh"]].copy() if "price_eur_mwh" in df.columns else df[["zone", "timestamp_utc"]].copy()
    for name in BASELINE_NAMES:
        out[name] = predict_baseline(df, name)
    return out


def residual_interval(train_df: pd.DataFrame, baseline_name: str, zone: str) -> tuple[float, float]:
    work = train_df.loc[train_df["zone"] == zone].copy()
    if work.empty or "price_eur_mwh" not in work:
        return -50.0, 70.0
    pred = predict_baseline(work, baseline_name)
    residual = pd.to_numeric(work["price_eur_mwh"], errors="coerce") - pred
    residual = residual[np.isfinite(residual)]
    if len(residual) < 24:
        return -50.0, 70.0
    return float(residual.quantile(0.025)), float(residual.quantile(0.975))

