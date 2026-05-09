from __future__ import annotations

import argparse

from src.config import DATA_RAW_AUDIT_DIR, DATA_RAW_DIR
from src.io_utils import ensure_dirs, utc_now, write_json


def fetch_omie() -> dict:
    ensure_dirs()
    fetched_at_utc = utc_now()
    instruction_path = DATA_RAW_AUDIT_DIR / "omie" / "manual_download_needed.md"
    instruction_path.parent.mkdir(parents=True, exist_ok=True)
    instruction_path.write_text(
        "# OMIE manual download needed\n\n"
        "First-pass automatic download is intentionally conservative because OMIE file endpoints and formats change. "
        "Download official day-ahead hourly market prices for Spain from OMIE and place frozen files under "
        "`data_raw/omie/`. Cleaners expect columns that can be mapped to delivery timestamp and EUR/MWh price.\n\n"
        "Required metadata for manual files: source URL, download time in UTC, publication/availability time if provided, "
        "and original resolution. If quarter-hour prices are present, keep raw rows; preprocessing will aggregate to hourly.\n",
        encoding="utf-8",
    )
    audit = {
        "source": "omie",
        "ok": False,
        "skipped": True,
        "reason": "Manual download utility placeholder emitted.",
        "manual_instruction_path": str(instruction_path),
        "target_dir": str(DATA_RAW_DIR / "omie"),
        "fetched_at_utc": fetched_at_utc.isoformat(),
    }
    write_json(DATA_RAW_AUDIT_DIR / "omie" / "fetch_report.json", audit)
    return audit


def _main() -> None:
    argparse.ArgumentParser(description="Emit OMIE manual download instructions.").parse_args()
    print(fetch_omie())


if __name__ == "__main__":
    _main()

