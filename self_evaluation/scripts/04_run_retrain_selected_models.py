from __future__ import annotations

import argparse
import json

from self_evaluation.config import ensure_base_dirs, normalise_run_id
from self_evaluation.models import run_selected_lgbm_retraining


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain selected LightGBM configs causally on each fold.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--include-tails", action="store_true", help="Retrain q0.025/q0.975 tail models. Full mode does this by default.")
    parser.add_argument("--skip-tails", action="store_true", help="Force residual-volatility intervals instead of tail retraining.")
    parser.add_argument("--require-lightgbm", action="store_true", help="Abort unless the real lightgbm package is importable.")
    args = parser.parse_args()
    ensure_base_dirs()
    run_id = normalise_run_id(args.run_id, smoke=args.smoke)
    include_tails = None
    if args.include_tails:
        include_tails = True
    if args.skip_tails:
        include_tails = False
    require_lightgbm = args.require_lightgbm or not args.smoke
    predictions, metrics = run_selected_lgbm_retraining(
        run_id=run_id,
        smoke=args.smoke,
        include_tails=include_tails,
        require_lightgbm=require_lightgbm,
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "smoke": args.smoke,
                "prediction_rows": int(len(predictions)),
                "metric_rows": int(len(metrics)),
                "require_lightgbm": require_lightgbm,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
