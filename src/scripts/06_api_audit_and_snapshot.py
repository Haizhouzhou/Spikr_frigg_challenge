from __future__ import annotations

import argparse

from src.config import AS_OF_UTC
from src.data_fetch.api_audit_pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit API/source access and download approved frozen snapshots.")
    parser.add_argument("--mode", choices=["audit", "selected-download", "final-refresh"], default="audit")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default="2026-05-09")
    parser.add_argument("--as-of-utc", default=AS_OF_UTC.isoformat())
    parser.add_argument("--max-test-days", type=int, default=3)
    parser.add_argument("--allow-electricity-maps-final", action="store_true")
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        start_date=args.start_date,
        end_date=args.end_date,
        as_of_utc=args.as_of_utc,
        max_test_days=args.max_test_days,
        allow_electricity_maps_final=args.allow_electricity_maps_final,
    )


if __name__ == "__main__":
    main()
