from __future__ import annotations

import argparse
import logging

from src.data_fetch.fetch_electricity_maps_audit import fetch_electricity_maps_audit
from src.data_fetch.fetch_ember import fetch_ember
from src.data_fetch.fetch_energy_charts import fetch_energy_charts
from src.data_fetch.fetch_entsoe import fetch_entsoe
from src.data_fetch.fetch_esios import fetch_esios
from src.data_fetch.fetch_eurostat import fetch_eurostat
from src.data_fetch.fetch_mibgas import fetch_mibgas
from src.data_fetch.fetch_omie import fetch_omie
from src.data_fetch.fetch_open_meteo import fetch_historical_forecast, fetch_live_forecast

LOGGER = logging.getLogger(__name__)


def fetch_all() -> list[dict]:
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
            LOGGER.exception("Fetcher failed unexpectedly: %s", fetcher.__name__)
            reports.append({"source": fetcher.__name__, "ok": False, "error": repr(exc)})
    return reports


def _main() -> None:
    argparse.ArgumentParser(description="Run all first-pass fetchers.").parse_args()
    logging.basicConfig(level=logging.INFO)
    for report in fetch_all():
        print(report)


if __name__ == "__main__":
    _main()

