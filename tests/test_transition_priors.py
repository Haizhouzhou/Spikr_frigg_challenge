from __future__ import annotations

import pandas as pd

from src.features.transition_priors import add_transition_prior_features


def test_transition_prior_uses_prior_rows_only():
    df = pd.DataFrame(
        {
            "zone": ["DE-LU"] * 5,
            "timestamp_utc": pd.date_range("2026-01-05", periods=5, freq="7D", tz="UTC"),
            "hour_local": [1] * 5,
            "day_of_week_local": [0] * 5,
            "price_eur_mwh": [10, 20, 30, 40, 50],
            "previous_known_curve_same_local_hour_price": [5] * 5,
        }
    )
    out, _ = add_transition_prior_features(df)
    assert out.iloc[0]["prevcurve_to_target_delta_prior_h_4w_mean"] == 0
    assert out.iloc[1]["prevcurve_to_target_delta_prior_h_4w_mean"] == 5

