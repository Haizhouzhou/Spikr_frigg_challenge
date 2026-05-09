from __future__ import annotations

import argparse
import logging

from src.data_fetch.fetch_all import fetch_all
from src.io_utils import ensure_dirs


def main() -> None:
    ensure_dirs()
    reports = fetch_all()
    print({"reports": len(reports), "ok": sum(1 for report in reports if report.get("ok", True))})


if __name__ == "__main__":
    argparse.ArgumentParser(description="Fetch API/scripted sources into data_raw.").parse_args()
    logging.basicConfig(level=logging.INFO)
    main()

