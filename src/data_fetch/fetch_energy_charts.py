from __future__ import annotations

import argparse
from typing import Any

import pandas as pd
import requests

from src.config import DATA_RAW_AUDIT_DIR, DATA_RAW_DIR
from src.io_utils import ensure_dirs, save_raw_snapshot, utc_now, write_json

BASE_URL = "https://api.energy-charts.info"


def _try_get(session: requests.Session, endpoint: str, params: dict[str, Any], fetched_at_utc: pd.Timestamp) -> dict:
    try:
        response = session.get(f"{BASE_URL}{endpoint}", params=params, timeout=30)
        report = {
            "endpoint": endpoint,
            "params": params,
            "status_code": response.status_code,
            "ok": response.status_code < 400,
            "content_type": response.headers.get("content-type"),
            "bytes": len(response.content),
        }
        if response.status_code < 400:
            try:
                payload: Any = response.json()
            except Exception:
                payload = response.text
            path = save_raw_snapshot(payload, "energy_charts", endpoint.strip("/").replace("/", "_"), fetched_at_utc)
            report["snapshot_path"] = str(path)
        else:
            report["text"] = response.text[:500]
        return report
    except Exception as exc:
        return {"endpoint": endpoint, "params": params, "ok": False, "error": repr(exc)}


def fetch_energy_charts() -> dict:
    ensure_dirs()
    fetched_at_utc = utc_now()
    session = requests.Session()
    start = "2024-01-01"
    end = "2026-05-09"
    endpoint_attempts = []
    for bzn in ("DE-LU", "ES"):
        endpoint_attempts.append(_try_get(session, "/price", {"bzn": bzn, "start": start, "end": end}, fetched_at_utc))
    for country in ("de", "es"):
        endpoint_attempts.append(_try_get(session, "/public_power", {"country": country, "start": start, "end": end}, fetched_at_utc))
        endpoint_attempts.append(_try_get(session, "/total_power", {"country": country, "start": start, "end": end}, fetched_at_utc))

    coverage_rows = []
    for attempt in endpoint_attempts:
        coverage_rows.append(
            {
                "endpoint": attempt.get("endpoint"),
                "params": str(attempt.get("params")),
                "ok": attempt.get("ok", False),
                "status_code": attempt.get("status_code"),
                "bytes": attempt.get("bytes", 0),
                "snapshot_path": attempt.get("snapshot_path"),
                "error": attempt.get("error") or attempt.get("text", ""),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage_path = DATA_RAW_AUDIT_DIR / "energy_charts" / "coverage_report.csv"
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(coverage_path, index=False)
    audit = {
        "source": "energy_charts",
        "base_url": BASE_URL,
        "fetched_at_utc": fetched_at_utc.isoformat(),
        "coverage_report": str(coverage_path),
        "attempts": endpoint_attempts,
    }
    write_json(DATA_RAW_AUDIT_DIR / "energy_charts" / "fetch_report.json", audit)
    return audit


def _main() -> None:
    parser = argparse.ArgumentParser(description="Audit/fetch Energy-Charts endpoints.")
    parser.parse_args()
    print(fetch_energy_charts())


if __name__ == "__main__":
    _main()

