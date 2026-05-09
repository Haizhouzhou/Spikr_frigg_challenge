from __future__ import annotations

import argparse
import json

from self_evaluation.config import ensure_base_dirs, normalise_run_id, weather_modes_from_arg
from self_evaluation.folds import build_fold_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build isolated fold train/validation datasets.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--weather-mode", default="both", help="strict_no_weather, weather_archive_assumption, or both")
    args = parser.parse_args()
    ensure_base_dirs()
    run_id = normalise_run_id(args.run_id, smoke=args.smoke)
    weather_modes = weather_modes_from_arg(args.weather_mode)
    fold_index = build_fold_datasets(run_id=run_id, weather_modes=weather_modes, smoke=args.smoke)
    print(
        json.dumps(
            {
                "run_id": run_id,
                "smoke": args.smoke,
                "weather_modes": list(weather_modes),
                "fold_count": int(len(fold_index)),
                "leakage_check_failures": int((~fold_index["leakage_check_pass"]).sum()) if not fold_index.empty else 0,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
