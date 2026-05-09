from __future__ import annotations

import argparse

from src.audit.dataset_catalog import validate_catalog


def main() -> None:
    argparse.ArgumentParser(description="Validate generated Spikr dataset catalog artifacts.").parse_args()
    print(validate_catalog())


if __name__ == "__main__":
    main()
