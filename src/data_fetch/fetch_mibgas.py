from __future__ import annotations

import argparse
from io import StringIO

import pandas as pd
import requests

from src.config import DATA_RAW_AUDIT_DIR, DATA_RAW_DIR
from src.io_utils import ensure_dirs, save_raw_snapshot, utc_now, write_json, write_parquet_or_csv

CANDIDATE_URLS = [
    "https://www.mibgas.es/en/file-access/MIBGAS_Data.csv",
    "https://www.mibgas.es/file-access/MIBGAS_Data.csv",
]


def fetch_mibgas() -> dict:
    ensure_dirs()
    fetched_at_utc = utc_now()
    session = requests.Session()
    attempts = []
    parsed_path = None
    for url in CANDIDATE_URLS:
        try:
            response = session.get(url, timeout=30)
            attempt = {"url": url, "status_code": response.status_code, "ok": response.status_code < 400, "bytes": len(response.content)}
            if response.status_code < 400 and response.text.strip():
                raw_path = save_raw_snapshot(pd.DataFrame({"raw_csv": [response.text]}), "mibgas", "price_volume_index_raw_text", fetched_at_utc)
                attempt["snapshot_path"] = str(raw_path)
                try:
                    parsed = pd.read_csv(StringIO(response.text), sep=None, engine="python")
                    parsed["source"] = "mibgas"
                    parsed["fetched_at_utc"] = fetched_at_utc
                    parsed["available_at_utc"] = fetched_at_utc
                    parsed_path = write_parquet_or_csv(parsed, DATA_RAW_DIR / "mibgas" / f"mibgas_daily_gas_proxy__fetched_{fetched_at_utc.strftime('%Y%m%dT%H%M%SZ')}.csv")
                    attempt["parsed_path"] = str(parsed_path)
                    attempts.append(attempt)
                    break
                except Exception as exc:
                    attempt["parse_error"] = repr(exc)
            else:
                attempt["text"] = response.text[:300]
            attempts.append(attempt)
        except Exception as exc:
            attempts.append({"url": url, "ok": False, "error": repr(exc)})

    if parsed_path is None:
        instruction_path = DATA_RAW_AUDIT_DIR / "mibgas" / "manual_download_needed.md"
        instruction_path.parent.mkdir(parents=True, exist_ok=True)
        instruction_path.write_text(
            "# MIBGAS manual download needed\n\n"
            "Automatic first-pass download did not find a stable CSV endpoint. Download the MIBGAS price and volume index "
            "CSV manually from the official MIBGAS publication site and place it under `data_raw/mibgas/`.\n",
            encoding="utf-8",
        )

    audit = {"source": "mibgas", "fetched_at_utc": fetched_at_utc.isoformat(), "parsed_path": str(parsed_path) if parsed_path else None, "attempts": attempts}
    write_json(DATA_RAW_AUDIT_DIR / "mibgas" / "fetch_report.json", audit)
    return audit


def _main() -> None:
    argparse.ArgumentParser(description="Fetch MIBGAS gas proxy data.").parse_args()
    print(fetch_mibgas())


if __name__ == "__main__":
    _main()

