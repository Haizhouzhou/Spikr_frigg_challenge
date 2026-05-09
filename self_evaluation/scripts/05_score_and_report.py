from __future__ import annotations

import argparse
import json

from self_evaluation.config import ensure_base_dirs, normalise_run_id
from self_evaluation.reporting import generate_score_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate self-evaluation scores, gates, reports, and figures.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    ensure_base_dirs()
    run_id = normalise_run_id(args.run_id, smoke=args.smoke)
    report = generate_score_report(run_id=run_id, smoke=args.smoke)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
