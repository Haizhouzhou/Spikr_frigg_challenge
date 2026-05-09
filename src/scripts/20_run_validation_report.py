from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import FINAL_OUTPUTS_DIR, OUTPUTS_DIR, RESULTS_DIR, TEAM_NAME
from src.reporting.plots import plot_final_forecast, plot_leaderboard


def _read_csv_optional(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validation report and plots.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    suffix = "_smoke" if args.smoke else ""
    report_dir = OUTPUTS_DIR / "reports"
    plot_dir = report_dir / "validation_plots"
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    baseline = _read_csv_optional(RESULTS_DIR / f"baseline_leaderboard{suffix}.csv")
    by_zone = _read_csv_optional(RESULTS_DIR / f"baseline_by_zone{suffix}.csv")
    by_hour = _read_csv_optional(RESULTS_DIR / f"baseline_by_hour{suffix}.csv")
    by_regime = _read_csv_optional(RESULTS_DIR / f"baseline_by_regime{suffix}.csv")
    lgbm = _read_csv_optional(RESULTS_DIR / f"lgbm_qsweep_leaderboard{suffix}.csv")
    final_leaderboard = _read_csv_optional(RESULTS_DIR / f"final_model_leaderboard{suffix}.csv")
    pred_path = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions{suffix}.csv"
    predictions = _read_csv_optional(pred_path)

    summary = final_leaderboard if not final_leaderboard.empty else baseline
    summary.to_csv(RESULTS_DIR / f"validation_summary{suffix}.csv", index=False)
    by_zone.to_csv(RESULTS_DIR / f"validation_by_zone{suffix}.csv", index=False)
    by_hour.to_csv(RESULTS_DIR / f"validation_by_hour{suffix}.csv", index=False)
    by_regime.to_csv(RESULTS_DIR / f"validation_by_regime{suffix}.csv", index=False)

    plot_paths = []
    if not predictions.empty:
        plot_paths.extend(plot_final_forecast(predictions, plot_dir))
    for frame, name in [(baseline, "Baseline Leaderboard"), (lgbm, "LightGBM Leaderboard"), (final_leaderboard, "Final Model Leaderboard")]:
        path = plot_leaderboard(frame, plot_dir, name)
        if path:
            plot_paths.append(path)

    lines = [
        "# Validation Report",
        "",
        f"Smoke run: {args.smoke}",
        "",
        "## Gates",
        "",
        f"- Final prediction file exists: {pred_path.exists()}",
        f"- Baseline leaderboard rows: {len(baseline)}",
        f"- LightGBM leaderboard rows: {len(lgbm)}",
        f"- Final selector rows: {len(final_leaderboard)}",
        f"- Plot files: {len(plot_paths)}",
        "",
        "## Selected Models",
        "",
    ]
    if not final_leaderboard.empty:
        for _, row in final_leaderboard.loc[final_leaderboard["accepted"].astype(bool)].iterrows():
            lines.append(f"- {row['zone']}: {row['candidate_family']} / {row['candidate_name']} / score {row['weighted_score']:.4f}")
    lines.extend(
        [
            "",
            "## Leakage Controls",
            "",
            "- Matrix builder enforces identical feature columns by zone.",
            "- Feature availability is bounded by each simulated as-of timestamp.",
            "- Electricity Maps is excluded by source/path checks and packaging allowlist.",
            "- Sample-offset timestamp export is generated only as a string-compatibility copy; values are not shifted.",
        ]
    )
    report_path = report_dir / f"validation_report{suffix}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()

