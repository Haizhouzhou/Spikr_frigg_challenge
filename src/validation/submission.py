from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import EVAL_END_UTC, EVAL_START_UTC, LOCAL_TZ, SUBMISSION_TIMESTAMP_MODE, TIMESTAMP_MODES

EXPECTED_COLUMNS = [
    "timestamp",
    "DE-LU p025",
    "DE-LU p50",
    "DE-LU p975",
    "ES p025",
    "ES p50",
    "ES p975",
]


def expected_timestamp_strings(mode: str = SUBMISSION_TIMESTAMP_MODE) -> list[str]:
    """Return the required 24 timestamp strings for a submission export mode."""
    if mode not in TIMESTAMP_MODES:
        raise ValueError(f"Unknown timestamp mode {mode!r}; expected one of {TIMESTAMP_MODES}")
    utc_index = pd.date_range(EVAL_START_UTC, EVAL_END_UTC, freq="h", tz="UTC")
    if mode == "statement_cest":
        return [ts.tz_convert(LOCAL_TZ).isoformat() for ts in utc_index]
    shifted = utc_index + pd.Timedelta(hours=2)
    return [ts.strftime("%Y-%m-%dT%H:%M:%S+01:00") for ts in shifted]


def expected_utc_grid() -> pd.Series:
    return pd.Series(pd.date_range(EVAL_START_UTC, EVAL_END_UTC, freq="h", tz="UTC"))


def validate_submission(df: pd.DataFrame, timestamp_mode: str | None = None) -> None:
    """Raise ValueError if a submission dataframe violates the fixed Spikr contract."""
    mode = timestamp_mode or "utc_equivalent"
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Columns must be exactly {EXPECTED_COLUMNS}; got {list(df.columns)}")
    if len(df) != 24:
        raise ValueError(f"Submission must have 24 rows; got {len(df)}")
    if df.isna().any().any():
        missing = df.isna().sum()
        raise ValueError(f"Submission contains missing values: {missing[missing > 0].to_dict()}")
    if df["timestamp"].duplicated().any():
        raise ValueError("Submission timestamps must be unique")

    if mode in TIMESTAMP_MODES:
        expected_strings = expected_timestamp_strings(mode)
        if df["timestamp"].astype(str).tolist() != expected_strings:
            raise ValueError(f"Timestamp strings do not match mode {mode}")
        if mode == "sample_offset_compat":
            timestamps = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            if timestamps.isna().any():
                bad_rows = df.index[timestamps.isna()].tolist()
                raise ValueError(f"Unparseable timestamps at rows {bad_rows}")
            if not (timestamps.diff().iloc[1:] == pd.Timedelta(hours=1)).all():
                raise ValueError("Sample-compatible timestamps must remain hourly spaced")
            timestamps = None
    else:
        timestamps = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if timestamps.isna().any():
            bad_rows = df.index[timestamps.isna()].tolist()
            raise ValueError(f"Unparseable timestamps at rows {bad_rows}")

    if mode != "sample_offset_compat":
        timestamps = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        expected = expected_utc_grid()
        if not timestamps.reset_index(drop=True).equals(expected):
            raise ValueError(
                "Timestamps must be ordered hourly from "
                f"{EVAL_START_UTC.isoformat()} to {EVAL_END_UTC.isoformat()} UTC"
            )

    for zone in ("DE-LU", "ES"):
        p025 = pd.to_numeric(df[f"{zone} p025"], errors="coerce")
        p50 = pd.to_numeric(df[f"{zone} p50"], errors="coerce")
        p975 = pd.to_numeric(df[f"{zone} p975"], errors="coerce")
        if p025.isna().any() or p50.isna().any() or p975.isna().any():
            raise ValueError(f"{zone} quantile columns must be numeric")
        if not ((p025 <= p50) & (p50 <= p975)).all():
            raise ValueError(f"{zone} quantiles must satisfy p025 <= p50 <= p975")
        if not p50.between(-500, 1000, inclusive="both").all():
            raise ValueError(f"{zone} p50 values must be in plausible range [-500, 1000]")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Spikr prediction CSV.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--timestamp-mode", choices=["utc_equivalent", *TIMESTAMP_MODES], default="utc_equivalent")
    args = parser.parse_args()
    validate_submission(pd.read_csv(args.csv_path), None if args.timestamp_mode == "utc_equivalent" else args.timestamp_mode)
    print(f"valid submission: {args.csv_path}")


if __name__ == "__main__":
    _main()
