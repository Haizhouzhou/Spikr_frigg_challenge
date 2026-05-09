from __future__ import annotations

import pandas as pd
import pytest

from src.validation.checks import assert_no_feature_availability_leak


def test_feature_availability_leak_fails():
    df = pd.DataFrame(
        {
            "feature_available_at_utc": [pd.Timestamp("2026-01-02T00:00:00Z")],
            "simulated_as_of_utc": [pd.Timestamp("2026-01-01T00:00:00Z")],
        }
    )
    with pytest.raises(ValueError):
        assert_no_feature_availability_leak(df, "x")

