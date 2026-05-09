from __future__ import annotations

import argparse
import json

from self_evaluation.baselines import run_baselines
from self_evaluation.config import ensure_base_dirs, normalise_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Score baseline formulas on self-evaluation folds.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    ensure_base_dirs()
    run_id = normalise_run_id(args.run_id, smoke=args.smoke)
    predictions, metrics = run_baselines(run_id=run_id, smoke=args.smoke)
    print(
        json.dumps(
            {
                "run_id": run_id,
                "smoke": args.smoke,
                "prediction_rows": int(len(predictions)),
                "metric_rows": int(len(metrics)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
