from __future__ import annotations

import numpy as np
import pandas as pd


def add_transition_prior_features(train: pd.DataFrame, eval_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    train_out = train.sort_values(["zone", "timestamp_utc"]).copy()
    for col in [
        "prevcurve_to_target_delta_prior_h_4w_mean",
        "prevcurve_to_target_delta_prior_h_4w_median",
        "prevcurve_to_target_delta_prior_h_12w_mean",
        "prevcurve_to_target_delta_prior_h_12w_median",
        "prevcurve_to_target_delta_prior_h_52w_mean",
        "prevcurve_to_target_delta_prior_h_52w_median",
        "prevcurve_to_target_delta_prior_h_12w_trimmed",
    ]:
        train_out[col] = np.nan
    train_out["target_delta"] = train_out["price_eur_mwh"] - train_out["previous_known_curve_same_local_hour_price"]

    pieces = []
    for _, group in train_out.groupby(["zone", "day_of_week_local", "hour_local"], sort=False):
        z = group.sort_values("timestamp_utc").copy()
        shifted = z["target_delta"].shift(1)
        for weeks in [4, 12, 52]:
            z[f"prevcurve_to_target_delta_prior_h_{weeks}w_mean"] = shifted.rolling(weeks, min_periods=1).mean().fillna(0.0)
            z[f"prevcurve_to_target_delta_prior_h_{weeks}w_median"] = shifted.rolling(weeks, min_periods=1).median().fillna(0.0)
        z["prevcurve_to_target_delta_prior_h_12w_trimmed"] = (
            shifted.rolling(12, min_periods=1)
            .apply(lambda values: float(pd.Series(values).sort_values().iloc[1:-1].mean()) if len(values) > 4 else float(pd.Series(values).mean()), raw=False)
            .fillna(0.0)
        )
        pieces.append(z)
    train_out = pd.concat(pieces, ignore_index=True).sort_values(["zone", "timestamp_utc"])

    eval_out = None
    if eval_df is not None:
        eval_out = eval_df.copy()
        rows = []
        for row in eval_out.itertuples(index=False):
            pool = train_out[
                (train_out["zone"] == row.zone)
                & (train_out["hour_local"] == row.hour_local)
                & (train_out["day_of_week_local"] == row.day_of_week_local)
                & train_out["target_delta"].notna()
            ].sort_values("timestamp_utc")
            values = {}
            for weeks in [4, 12, 52]:
                vals = pool.tail(weeks)["target_delta"]
                values[f"prevcurve_to_target_delta_prior_h_{weeks}w_mean"] = float(vals.mean()) if not vals.empty else 0.0
                values[f"prevcurve_to_target_delta_prior_h_{weeks}w_median"] = float(vals.median()) if not vals.empty else 0.0
            vals12 = pool.tail(12)["target_delta"].sort_values()
            if len(vals12) > 4:
                vals12 = vals12.iloc[1:-1]
            values["prevcurve_to_target_delta_prior_h_12w_trimmed"] = float(vals12.mean()) if not vals12.empty else 0.0
            rows.append(values)
        eval_out = pd.concat([eval_out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return train_out, eval_out
