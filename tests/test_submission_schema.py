from __future__ import annotations

import pandas as pd
import pytest

from src.validation.submission import EXPECTED_COLUMNS, expected_timestamp_strings, validate_submission


def _valid_df():
    df = pd.DataFrame({"timestamp": expected_timestamp_strings("statement_cest")})
    for zone in ["DE-LU", "ES"]:
        df[f"{zone} p025"] = 10.0
        df[f"{zone} p50"] = 20.0
        df[f"{zone} p975"] = 30.0
    return df[EXPECTED_COLUMNS]


def test_valid_submission_passes():
    validate_submission(_valid_df(), "statement_cest")


def test_crossing_fails():
    df = _valid_df()
    df.loc[0, "DE-LU p025"] = 25.0
    with pytest.raises(ValueError):
        validate_submission(df, "statement_cest")

