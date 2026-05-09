from __future__ import annotations

import argparse
import json

from src.features.build_matrix import build_model_matrices, write_model_matrices, write_phase0_reports
from src.io_utils import ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-safe historical and eval model matrices.")
    parser.add_argument("--smoke", action="store_true", help="Build a small recent subset for login-node smoke tests.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true", help="Accepted for Slurm resume-compatible command contracts.")
    args = parser.parse_args()
    ensure_dirs()
    write_phase0_reports()
    result = build_model_matrices(smoke=args.smoke)
    outputs = write_model_matrices(result, smoke=args.smoke)
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

