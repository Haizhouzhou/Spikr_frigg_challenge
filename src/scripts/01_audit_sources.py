from __future__ import annotations

import argparse
import logging

from src.audit.audit_source import audit_file
from src.audit.build_source_decision_matrix import build_source_decision_matrix
from src.audit.inventory_eraa_zip import inventory_eraa_zip
from src.config import DATA_RAW_DIR
from src.data_fetch.fetch_electricity_maps_audit import fetch_electricity_maps_audit
from src.data_fetch.fetch_ember import fetch_ember
from src.data_fetch.fetch_energy_charts import fetch_energy_charts
from src.data_fetch.fetch_entsoe import fetch_entsoe
from src.data_fetch.fetch_esios import fetch_esios
from src.data_fetch.fetch_eurostat import fetch_eurostat
from src.data_fetch.fetch_mibgas import fetch_mibgas
from src.data_fetch.fetch_omie import fetch_omie
from src.data_fetch.fetch_open_meteo import fetch_historical_forecast, fetch_live_forecast
from src.io_utils import ensure_dirs

LOGGER = logging.getLogger(__name__)


def main() -> None:
    ensure_dirs()
    fetchers = [
        fetch_live_forecast,
        fetch_historical_forecast,
        fetch_energy_charts,
        fetch_mibgas,
        fetch_ember,
        fetch_eurostat,
        fetch_electricity_maps_audit,
        fetch_omie,
        fetch_esios,
        fetch_entsoe,
    ]
    reports = []
    for fetcher in fetchers:
        try:
            reports.append(fetcher())
        except Exception as exc:
            LOGGER.exception("Audit fetcher failed: %s", fetcher.__name__)
            reports.append({"source": fetcher.__name__, "ok": False, "error": repr(exc)})

    inventory_path = inventory_eraa_zip()
    audited = []
    for raw_file in DATA_RAW_DIR.glob("*/*"):
        if raw_file.is_file() and raw_file.suffix.lower() in {".csv", ".json", ".parquet"}:
            try:
                audited.append(audit_file(raw_file))
            except Exception as exc:
                LOGGER.warning("Could not audit %s: %s", raw_file, exc)
    matrix = build_source_decision_matrix()
    print({"fetch_reports": len(reports), "audited_files": len(audited), "eraa_inventory": str(inventory_path), "decision_matrix_rows": len(matrix)})


if __name__ == "__main__":
    argparse.ArgumentParser(description="Run source access tests and raw-file audits.").parse_args()
    logging.basicConfig(level=logging.INFO)
    main()

