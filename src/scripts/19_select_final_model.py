from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import CENTRAL_QUANTILES, MODELS_DIR, OUTPUTS_DIR, RESULTS_DIR, ZONES
from src.io_utils import write_json


def _read_csv_optional(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Select final model or fallback baseline.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    suffix = "_smoke" if args.smoke else ""
    (MODELS_DIR / "final").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "final").mkdir(parents=True, exist_ok=True)

    baseline = _read_csv_optional(RESULTS_DIR / f"baseline_leaderboard{suffix}.csv")
    lgbm = _read_csv_optional(RESULTS_DIR / f"lgbm_qsweep_leaderboard{suffix}.csv")
    rows = []
    selected = {}
    for zone in ZONES:
        zone_base = baseline.loc[baseline["zone"].eq(zone)].sort_values("weighted_score") if not baseline.empty else pd.DataFrame()
        if zone_base.empty:
            raise ValueError(f"No baseline leaderboard rows for {zone}")
        best_base = zone_base.iloc[0].to_dict()
        candidates = [
            {
                "zone": zone,
                "candidate_family": "baseline",
                "candidate_name": best_base["baseline"],
                "weighted_score": float(best_base["weighted_score"]),
                "model_path": None,
                "feature_set": None,
                "quantile": 0.45,
                "accepted": True,
                "reason": "best validated baseline",
            }
        ]
        if not lgbm.empty and {"zone", "quantile", "weighted_score"} <= set(lgbm.columns):
            zone_lgbm = lgbm.loc[lgbm["zone"].eq(zone) & lgbm["quantile"].astype(float).isin(CENTRAL_QUANTILES)].sort_values("weighted_score")
            if not zone_lgbm.empty:
                best_lgbm = zone_lgbm.iloc[0].to_dict()
                accepted = float(best_lgbm["weighted_score"]) < float(best_base["weighted_score"])
                candidates.append(
                    {
                        "zone": zone,
                        "candidate_family": "lgbm_delta",
                        "candidate_name": best_lgbm["model_name"],
                        "weighted_score": float(best_lgbm["weighted_score"]),
                        "model_path": best_lgbm.get("model_path"),
                        "feature_set": best_lgbm.get("feature_set"),
                        "quantile": float(best_lgbm.get("quantile", 0.45)),
                        "accepted": accepted,
                        "reason": "beats baseline" if accepted else "did not beat best baseline",
                    }
                )
        winner = sorted(candidates, key=lambda row: (not row["accepted"], row["weighted_score"], 0 if row["candidate_family"] == "baseline" else 1))[0]
        if winner["candidate_family"] != "baseline" and winner["weighted_score"] >= best_base["weighted_score"]:
            winner = candidates[0]
        selected[zone] = winner
        rows.extend(candidates)

    leaderboard = pd.DataFrame(rows).sort_values(["zone", "weighted_score"])
    leaderboard.to_csv(RESULTS_DIR / f"final_model_leaderboard{suffix}.csv", index=False)
    leaderboard.to_csv(RESULTS_DIR / f"final_model_by_slice{suffix}.csv", index=False)
    report = {"smoke": args.smoke, "selected": selected, "rule": "Use LightGBM only if weighted q=0.45 validation beats best transition/seasonal baseline."}
    report_path = write_json(MODELS_DIR / "final" / f"model_selection_report{suffix}.json", report)
    summary_lines = ["# Final Model Selection", ""]
    for zone, row in selected.items():
        summary_lines.append(f"- {zone}: {row['candidate_family']} / {row['candidate_name']} (weighted_score={row['weighted_score']:.4f})")
    summary_path = OUTPUTS_DIR / "final" / f"model_selection_summary{suffix}.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "summary": str(summary_path), "selected": selected}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

