from __future__ import annotations

import pandas as pd


def add_regime_slices(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["slice_all"] = True
    out["slice_morning_ramp"] = out.get("is_morning_ramp", False)
    out["slice_solar_noon"] = out.get("is_solar_noon", False)
    out["slice_evening_ramp"] = out.get("is_evening_ramp", False)
    out["slice_low_residual_load"] = out.get("is_low_residual_load_regime", False)
    out["slice_high_residual_load"] = out.get("is_high_residual_load_regime", False)
    out["slice_high_wind"] = out.get("is_high_wind_regime", False)
    out["slice_high_solar"] = out.get("is_high_solar_regime", False)
    if "price_eur_mwh" in out.columns:
        out["slice_negative_price_actual"] = pd.to_numeric(out["price_eur_mwh"], errors="coerce") < 0
    else:
        out["slice_negative_price_actual"] = False
    out["slice_negative_price_risk"] = out.get("is_negative_price_risk_regime", False)
    out["slice_recent_high_volatility"] = out.get("is_recent_high_volatility", False)
    return out

