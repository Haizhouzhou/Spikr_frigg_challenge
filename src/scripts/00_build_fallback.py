from __future__ import annotations

import argparse

import pandas as pd

from src.config import OUTPUTS_DIR, TEAM_NAME
from src.io_utils import ensure_dirs
from src.time_grid import make_eval_grid
from src.validate_submission import validate_submission


def build_fallback() -> pd.DataFrame:
    grid = make_eval_grid()
    de_lu_p50 = pd.Series([75.0] * len(grid))
    es_p50 = pd.Series([65.0] * len(grid))
    df = pd.DataFrame(
        {
            "timestamp": grid["timestamp_submission_str"],
            "DE-LU p025": de_lu_p50 - 30.0,
            "DE-LU p50": de_lu_p50,
            "DE-LU p975": de_lu_p50 + 60.0,
            "ES p025": es_p50 - 30.0,
            "ES p50": es_p50,
            "ES p975": es_p50 + 60.0,
        }
    )
    validate_submission(df)
    return df


def main() -> None:
    ensure_dirs()
    df = build_fallback()
    out_path = OUTPUTS_DIR / "fallback" / f"{TEAM_NAME}_predictions.csv"
    df.to_csv(out_path, index=False)
    print(out_path)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Build a valid constant fallback submission.").parse_args()
    main()

