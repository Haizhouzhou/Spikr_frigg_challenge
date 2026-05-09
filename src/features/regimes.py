from __future__ import annotations

import pandas as pd


def add_regime_features(train: pd.DataFrame, eval_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    frames = [train.copy()]
    if eval_df is not None:
        frames.append(eval_df.copy())
    thresholds: dict[str, dict[str, float]] = {}
    out_frames = []
    for frame in frames:
        out_frames.append(frame)

    for zone, zone_train in train.groupby("zone"):
        thresholds[zone] = {
            "residual_low": float(zone_train["residual_load_proxy"].quantile(0.20)),
            "residual_high": float(zone_train["residual_load_proxy"].quantile(0.80)),
            "wind_high": float(zone_train["wind_proxy"].quantile(0.80)),
            "solar_high": float(zone_train["solar_proxy"].quantile(0.80)),
            "vol_high": float(zone_train["rolling_7d_std"].quantile(0.80)),
        }

    for frame in out_frames:
        for zone, th in thresholds.items():
            mask = frame["zone"].eq(zone)
            frame.loc[mask, "is_low_residual_load_regime"] = frame.loc[mask, "residual_load_proxy"] <= th["residual_low"]
            frame.loc[mask, "is_high_residual_load_regime"] = frame.loc[mask, "residual_load_proxy"] >= th["residual_high"]
            frame.loc[mask, "is_high_wind_regime"] = frame.loc[mask, "wind_proxy"] >= th["wind_high"]
            frame.loc[mask, "is_high_solar_regime"] = frame.loc[mask, "solar_proxy"] >= th["solar_high"]
            frame.loc[mask, "is_recent_high_volatility"] = frame.loc[mask, "rolling_7d_std"] >= th["vol_high"]
        for col in [
            "is_low_residual_load_regime",
            "is_high_residual_load_regime",
            "is_high_wind_regime",
            "is_high_solar_regime",
            "is_recent_high_volatility",
        ]:
            frame[col] = frame[col].fillna(False).astype(bool)
        frame["is_solar_cannibalization_hour"] = frame["is_solar_noon"].astype(bool) & frame["is_high_solar_regime"]
        frame["is_evening_scarcity_hour"] = frame["is_evening_ramp"].astype(bool) & frame["is_high_residual_load_regime"]
        frame["is_negative_price_risk_regime"] = frame["is_low_residual_load_regime"] & (frame["is_high_wind_regime"] | frame["is_high_solar_regime"])
        frame["solar_noon_x_shortwave"] = frame["is_solar_noon"].astype(float) * frame["shortwave_radiation"]
        frame["evening_ramp_x_residual_load"] = frame["is_evening_ramp"].astype(float) * frame["residual_load_proxy"]
        frame["morning_ramp_x_residual_load"] = frame["is_morning_ramp"].astype(float) * frame["residual_load_proxy"]
        frame["wind_x_low_residual_load"] = frame["wind_proxy"] * frame["is_low_residual_load_regime"].astype(float)
        frame["solar_x_workday"] = frame["solar_proxy"] * frame["is_workday"].astype(float)
        frame["gas_x_residual_load"] = frame["regional_gas_proxy"] * frame["residual_load_proxy"]
        frame["temperature_x_workday"] = frame["temperature_2m"] * frame["is_workday"].astype(float)
        frame["recent_volatility_x_residual_load"] = frame["rolling_7d_std"] * frame["residual_load_proxy"]
    return out_frames[0], out_frames[1] if eval_df is not None else None, thresholds

