from __future__ import annotations

import argparse

from src.audit.dataset_catalog import run_catalog_build


def main() -> None:
    argparse.ArgumentParser(description="Build Spikr dataset catalog, column dictionary, usability matrix, feature opportunities, and profiles.").parse_args()
    print(run_catalog_build())


if __name__ == "__main__":
    main()
