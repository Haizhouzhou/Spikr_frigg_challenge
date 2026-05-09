from __future__ import annotations

import argparse
import json

from self_evaluation.config import ensure_base_dirs, normalise_run_id, run_windows_dir
from self_evaluation.windows import build_eval_windows, write_eval_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Select causal historical self-evaluation windows.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    args = parser.parse_args()
    ensure_base_dirs()
    run_id = normalise_run_id(args.run_id, smoke=args.smoke)
    result = build_eval_windows(smoke=args.smoke, max_windows=args.max_windows)
    paths = write_eval_windows(run_windows_dir(run_id), result)
    print(json.dumps({"run_id": run_id, "smoke": args.smoke, **paths, **result.report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
