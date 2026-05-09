from __future__ import annotations

import pandas as pd

from src.validation.submission import expected_timestamp_strings


def test_timestamp_modes_are_distinct_and_24_rows():
    statement = expected_timestamp_strings("statement_cest")
    sample = expected_timestamp_strings("sample_offset_compat")
    assert len(statement) == len(sample) == 24
    assert statement[0] == "2026-05-11T02:00:00+02:00"
    assert sample[0] == "2026-05-11T02:00:00+01:00"
    assert pd.to_datetime(statement, utc=True)[0] == pd.Timestamp("2026-05-11T00:00:00Z")

