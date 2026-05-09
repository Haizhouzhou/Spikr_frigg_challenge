from __future__ import annotations

import argparse

import pandas as pd

from src.config import DATA_CLEANING_DIR
from src.io_utils import ensure_dirs
from src.preprocessing.clean_fuel import clean_fuel
from src.preprocessing.clean_long_term import clean_long_term
from src.preprocessing.clean_prices import clean_prices
from src.preprocessing.clean_weather import clean_weather


def main() -> None:
    ensure_dirs()
    outputs = {
        "prices": str(clean_prices()),
        "weather": str(clean_weather()),
        "fuel": str(clean_fuel()),
        "long_term": str(clean_long_term()),
    }
    manifest_path = DATA_CLEANING_DIR / "cleaning_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"dataset": key, "output_path": value} for key, value in outputs.items()]).to_csv(manifest_path, index=False)
    outputs["cleaning_manifest"] = str(manifest_path)
    print(outputs)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Clean selected raw sources into data/.").parse_args()
    main()
