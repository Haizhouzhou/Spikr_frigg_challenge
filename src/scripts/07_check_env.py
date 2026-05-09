from __future__ import annotations

import os

from src.io_utils import load_env


def main() -> None:
    load_env()
    for name in ("ENTSOE_API_KEY", "EMBER_API_KEY", "ELECTRICITY_MAPS_TOKEN", "ALLOW_ELECTRICITY_MAPS_FINAL"):
        value = os.getenv(name)
        status = "FOUND" if value else "MISSING"
        length = len(value) if value else 0
        print(f"{name}: {status} length={length}")


if __name__ == "__main__":
    main()
