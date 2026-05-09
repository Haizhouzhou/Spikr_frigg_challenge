from __future__ import annotations

import pandas as pd

from src.features.previous_known_curve import build_previous_known_curve_features


def test_previous_known_curve_uses_legal_complete_curve():
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=48, freq="h")
    prices = pd.DataFrame(
        {
            "zone": "DE-LU",
            "timestamp_utc": ts,
            "price_eur_mwh": range(48),
            "available_at_utc": pd.Timestamp("2025-12-31T12:00:00Z"),
        }
    )
    targets = pd.DataFrame({"timestamp_utc": [pd.Timestamp("2026-01-03T00:00:00Z")], "simulated_as_of_utc": [pd.Timestamp("2026-01-02T00:00:00Z")]})
    features, _ = build_previous_known_curve_features(prices, "DE-LU", targets)
    assert bool(features["previous_known_curve_available"].iloc[0])

