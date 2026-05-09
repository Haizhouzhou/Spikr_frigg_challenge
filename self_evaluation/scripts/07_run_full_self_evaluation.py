from __future__ import annotations

import argparse
import shlex
import sys

from self_evaluation.config import ensure_base_dirs, normalise_run_id, weather_modes_from_arg
from self_evaluation.config import run_outputs_dir
from self_evaluation.environment import write_environment_report
from self_evaluation.folds import build_fold_datasets
from self_evaluation.baselines import run_baselines
from self_evaluation.models import run_selected_lgbm_retraining
from self_evaluation.reporting import generate_model_sheet, generate_score_report
from self_evaluation.windows import build_eval_windows, write_eval_windows
from self_evaluation.config import run_windows_dir
from self_evaluation.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full isolated self-evaluation workflow.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--weather-mode", default="both")
    parser.add_argument("--resume", action="store_true", help="Accepted for Slurm workflow compatibility; current steps are overwrite-safe.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-tails", action="store_true")
    parser.add_argument("--require-lightgbm", action="store_true", help="Abort unless the real lightgbm package is importable.")
    parser.add_argument("--max-windows", type=int, default=None, help="Limit selected windows for fast smoke/debug runs.")
    args = parser.parse_args()
    ensure_base_dirs()
    run_id = normalise_run_id(args.run_id, smoke=args.smoke)
    weather_modes = weather_modes_from_arg(args.weather_mode)
    require_lightgbm = args.require_lightgbm or not args.smoke
    result = build_eval_windows(smoke=args.smoke, max_windows=args.max_windows)
    write_eval_windows(run_windows_dir(run_id), result)
    build_fold_datasets(run_id=run_id, weather_modes=weather_modes, smoke=args.smoke)
    run_baselines(run_id=run_id, smoke=args.smoke, require_lightgbm=require_lightgbm)
    run_selected_lgbm_retraining(
        run_id=run_id,
        smoke=args.smoke,
        include_tails=False if args.skip_tails else None,
        require_lightgbm=require_lightgbm,
    )
    generate_score_report(run_id=run_id, smoke=args.smoke)
    generate_model_sheet(run_id=run_id)
    lgbm_report = read_json(run_outputs_dir(run_id) / "lgbm_retrain_report.json")
    write_environment_report(
        command_used=" ".join(shlex.quote(part) for part in sys.argv),
        estimator_backend=str(lgbm_report.get("estimator_backend", "unknown")),
        require_lightgbm=require_lightgbm,
        run_id=run_id,
    )
    print({"run_id": run_id, "status": "ok", "weather_modes": list(weather_modes), "smoke": args.smoke, "require_lightgbm": require_lightgbm})


if __name__ == "__main__":
    main()
