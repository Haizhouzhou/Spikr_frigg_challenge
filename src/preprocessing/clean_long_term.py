from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, DATA_RAW_DIR
from src.io_utils import write_parquet_or_csv


def _append_clean_file(rows: list[dict], source: str, path: Path, notes: str) -> None:
    if path.exists():
        rows.append(
            {
                "source": source,
                "raw_file": str(path),
                "timestamp_utc": pd.NaT,
                "available_at_utc": AS_OF_UTC,
                "selected": True,
                "notes": notes,
            }
        )


def clean_long_term() -> Path:
    rows: list[dict] = []
    _append_clean_file(rows, "ember", DATA_DIR / "long_term_ember.parquet", "normalized Ember long-term context")
    _append_clean_file(rows, "eurostat", DATA_DIR / "long_term_eurostat.parquet", "normalized Eurostat long-term context")
    _append_clean_file(rows, "eraa_2025", DATA_DIR / "long_term_eraa_inputs.parquet", "compact parsed ERAA long-term/scenario inputs")

    for source in ("ember", "eurostat", "eraa_2025"):
        source_dir = DATA_RAW_DIR / source
        for path in sorted(source_dir.glob("*")):
            if path.is_file():
                rows.append(
                    {
                        "source": source,
                        "raw_file": str(path),
                        "timestamp_utc": pd.NaT,
                        "available_at_utc": AS_OF_UTC,
                        "selected": False,
                        "notes": "raw/source file available for manual long-term feature selection",
                    }
                )
    out = pd.DataFrame(rows, columns=["source", "raw_file", "timestamp_utc", "available_at_utc", "selected", "notes"])
    return write_parquet_or_csv(out, DATA_DIR / "long_term_scenario_inputs.parquet")


def _main() -> None:
    argparse.ArgumentParser(description="Create long-term scenario input manifest.").parse_args()
    print(clean_long_term())


if __name__ == "__main__":
    _main()
