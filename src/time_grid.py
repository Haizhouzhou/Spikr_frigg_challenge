from __future__ import annotations

import pandas as pd

from src.config import EVAL_END_UTC, EVAL_START_UTC, LOCAL_TZ, SUBMISSION_TIMESTAMP_MODE
from src.validation.submission import expected_timestamp_strings


def make_eval_grid(timestamp_mode: str = SUBMISSION_TIMESTAMP_MODE) -> pd.DataFrame:
    """Return the fixed 24-hour evaluation grid in UTC and Europe/Berlin time."""
    utc_index = pd.date_range(EVAL_START_UTC, EVAL_END_UTC, freq="h", tz="UTC")
    local_index = utc_index.tz_convert(LOCAL_TZ)
    local_delivery_day = EVAL_START_UTC.tz_convert(LOCAL_TZ).date().isoformat()

    df = pd.DataFrame(
        {
            "timestamp_utc": utc_index,
            "timestamp_local": local_index,
            "timestamp_submission_str": expected_timestamp_strings(timestamp_mode),
            "local_hour": local_index.hour.astype(int),
            "local_date": [ts.date().isoformat() for ts in local_index],
            "local_delivery_day": local_delivery_day,
            "is_local_delivery_day_tail": utc_index.isin(
                [
                    pd.Timestamp("2026-05-11T22:00:00Z"),
                    pd.Timestamp("2026-05-11T23:00:00Z"),
                ]
            ),
        }
    )

    assert len(df) == 24, f"Expected 24 rows, got {len(df)}"
    assert df["timestamp_utc"].iloc[0] == EVAL_START_UTC
    assert df["timestamp_utc"].iloc[-1] == EVAL_END_UTC
    assert df.loc[df["timestamp_utc"] == pd.Timestamp("2026-05-11T22:00:00Z"), "is_local_delivery_day_tail"].item()
    assert df.loc[df["timestamp_utc"] == pd.Timestamp("2026-05-11T23:00:00Z"), "is_local_delivery_day_tail"].item()
    return df


if __name__ == "__main__":
    print(make_eval_grid().to_string(index=False))
