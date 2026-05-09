from __future__ import annotations

import argparse

from src.features.build_all_features import build_all_features
from src.io_utils import ensure_dirs


def main() -> None:
    ensure_dirs()
    print(build_all_features())


if __name__ == "__main__":
    argparse.ArgumentParser(description="Build offline feature stores.").parse_args()
    main()

