from __future__ import annotations

import argparse
import os

import requests

from src.config import DATA_RAW_AUDIT_DIR
from src.io_utils import ensure_dirs, env_flag, load_env, save_raw_snapshot, utc_now, write_json

BASE_URL = "https://api.electricitymap.org/v3"
ZONES_TO_TEST = ["DE", "DE-LU", "ES"]


def fetch_electricity_maps_audit() -> dict:
    ensure_dirs()
    load_env()
    fetched_at_utc = utc_now()
    token = os.getenv("ELECTRICITY_MAPS_TOKEN")
    final_allowed = env_flag("ALLOW_ELECTRICITY_MAPS_FINAL", default=False)
    if not token:
        audit = {
            "source": "electricity_maps",
            "audit_only": not final_allowed,
            "final_model_allowed": final_allowed,
            "ok": False,
            "skipped": True,
            "reason": "ELECTRICITY_MAPS_TOKEN not set",
            "fetched_at_utc": fetched_at_utc.isoformat(),
        }
        write_json(DATA_RAW_AUDIT_DIR / "electricity_maps" / "fetch_report.json", audit)
        return audit

    session = requests.Session()
    session.headers.update({"auth-token": token})
    attempts = []
    endpoints = [("/zones", {})]
    for zone in ZONES_TO_TEST:
        endpoints.extend(
            [
                ("/power-breakdown/latest", {"zone": zone}),
                ("/electricity-prices/latest", {"zone": zone}),
                ("/electricity-prices/history", {"zone": zone}),
            ]
        )
    for endpoint, params in endpoints:
        try:
            response = session.get(f"{BASE_URL}{endpoint}", params=params, timeout=30)
            attempt = {"endpoint": endpoint, "params": params, "status_code": response.status_code, "ok": response.status_code < 400, "bytes": len(response.content)}
            if response.status_code < 400:
                try:
                    payload = response.json()
                except Exception:
                    payload = {"text": response.text[:5000]}
                attempt["snapshot_path"] = str(save_raw_snapshot(payload, "electricity_maps", endpoint.strip("/").replace("/", "_"), fetched_at_utc))
            else:
                attempt["text"] = response.text[:500]
            attempts.append(attempt)
        except Exception as exc:
            attempts.append({"endpoint": endpoint, "params": params, "ok": False, "error": repr(exc)})

    audit = {
        "source": "electricity_maps",
        "audit_only": not final_allowed,
        "final_model_allowed": final_allowed,
        "fetched_at_utc": fetched_at_utc.isoformat(),
        "attempts": attempts,
        "license_note": "Excluded from final model outputs unless ALLOW_ELECTRICITY_MAPS_FINAL=true.",
    }
    write_json(DATA_RAW_AUDIT_DIR / "electricity_maps" / "fetch_report.json", audit)
    return audit


def _main() -> None:
    argparse.ArgumentParser(description="Audit Electricity Maps access without enabling final-model use by default.").parse_args()
    print(fetch_electricity_maps_audit())


if __name__ == "__main__":
    _main()

