from __future__ import annotations

import argparse
import os

import requests

from src.config import DATA_RAW_AUDIT_DIR
from src.io_utils import ensure_dirs, load_env, save_raw_snapshot, utc_now, write_json

BASE_URL = "https://api.esios.ree.es"


def fetch_esios() -> dict:
    ensure_dirs()
    load_env()
    fetched_at_utc = utc_now()
    token = os.getenv("ESIOS_TOKEN")
    if not token:
        audit = {"source": "esios_ree", "ok": False, "skipped": True, "reason": "ESIOS_TOKEN not set", "fetched_at_utc": fetched_at_utc.isoformat()}
        write_json(DATA_RAW_AUDIT_DIR / "esios_ree" / "fetch_report.json", audit)
        return audit
    headers = {"x-api-key": token, "Accept": "application/json; application/vnd.esios-api-v1+json"}
    try:
        response = requests.get(f"{BASE_URL}/indicators", headers=headers, timeout=30)
        audit = {"source": "esios_ree", "status_code": response.status_code, "ok": response.status_code < 400, "bytes": len(response.content), "fetched_at_utc": fetched_at_utc.isoformat()}
        if response.status_code < 400:
            audit["snapshot_path"] = str(save_raw_snapshot(response.json(), "esios_ree", "indicators_connectivity", fetched_at_utc))
        else:
            audit["text"] = response.text[:500]
    except Exception as exc:
        audit = {"source": "esios_ree", "ok": False, "error": repr(exc), "fetched_at_utc": fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "esios_ree" / "fetch_report.json", audit)
    return audit


def _main() -> None:
    argparse.ArgumentParser(description="Test ESIOS API connectivity.").parse_args()
    print(fetch_esios())


if __name__ == "__main__":
    _main()

