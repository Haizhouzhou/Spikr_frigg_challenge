from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, FALLBACK_OUTPUTS_DIR, METADATA_DIR, RESULTS_DIR, TEAM_NAME, ZONES
from src.io.data_loaders import read_table
from src.io_utils import write_json
from src.models.baselines import BASELINE_NAMES, all_baseline_predictions, predict_baseline, residual_interval
from src.validation.folds import add_validation_fold_flags, weighted_validation_score
from src.validation.scoring import metric_row, scoring_loss, score_dataframe
from src.validation.submission import EXPECTED_COLUMNS, expected_timestamp_strings, validate_submission


def _zone_key(zone: str) -> str:
    return "de_lu" if zone == "DE-LU" else "es"


def _load_matrix(zone: str, kind: str = "all_days", smoke: bool = False) -> pd.DataFrame:
    suffix = "_smoke" if smoke else ""
    return read_table(DATA_DIR / f"model_matrix_{kind}_{_zone_key(zone)}{suffix}.parquet")


def _load_eval(zone: str, smoke: bool = False) -> pd.DataFrame:
    suffix = "_smoke" if smoke else ""
    return read_table(DATA_DIR / f"eval_features_{_zone_key(zone)}{suffix}.parquet")


def _fold_scores(df: pd.DataFrame, pred_col: str) -> dict[str, float]:
    folds = {
        "recent_spring_mondays": "fold_recent_spring_mondays",
        "recent_mondays": "fold_recent_mondays",
        "all_mondays": "fold_all_mondays",
        "rolling_all_days": "fold_rolling_all_days",
        "last_30_days": "fold_last_30_days",
    }
    scores = {}
    for label, col in folds.items():
        mask = df[col].astype(bool)
        scores[label] = scoring_loss(df.loc[mask, "price_eur_mwh"], df.loc[mask, pred_col]) if mask.any() else float("nan")
    scores["weighted_score"] = weighted_validation_score(scores)
    return scores


def _build_submission(eval_frames: dict[str, pd.DataFrame], train_df: pd.DataFrame, selected: dict[str, str]) -> pd.DataFrame:
    timestamps = expected_timestamp_strings("statement_cest")
    out = pd.DataFrame({"timestamp": timestamps})
    for zone in ZONES:
        pred = predict_baseline(eval_frames[zone], selected[zone]).reset_index(drop=True)
        lo_resid, hi_resid = residual_interval(train_df, selected[zone], zone)
        p025 = pred + lo_resid
        p975 = pred + hi_resid
        out[f"{zone} p50"] = pred.round(2)
        out[f"{zone} p025"] = pd.concat([p025, pred], axis=1).min(axis=1).round(2)
        out[f"{zone} p975"] = pd.concat([p975, pred], axis=1).max(axis=1).round(2)
    out = out[EXPECTED_COLUMNS]
    validate_submission(out, "statement_cest")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate baseline models.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FALLBACK_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""

    train = pd.concat([_load_matrix(zone, smoke=args.smoke) for zone in ZONES], ignore_index=True)
    train["timestamp_utc"] = pd.to_datetime(train["timestamp_utc"], utc=True, errors="coerce")
    train = add_validation_fold_flags(train)
    eval_frames = {zone: _load_eval(zone, smoke=args.smoke) for zone in ZONES}

    prediction_frames = []
    leaderboard_rows = []
    for zone, zone_df in train.groupby("zone"):
        preds = all_baseline_predictions(zone_df)
        scored = zone_df[["zone", "timestamp_utc", "price_eur_mwh"]].merge(preds.drop(columns=["price_eur_mwh"], errors="ignore"), on=["zone", "timestamp_utc"])
        scored = add_validation_fold_flags(scored)
        prediction_frames.append(scored)
        for name in BASELINE_NAMES:
            scores = _fold_scores(scored, name)
            row = {"zone": zone, "baseline": name, **scores, **metric_row(scored["price_eur_mwh"], scored[name])}
            leaderboard_rows.append(row)

    validation_predictions = pd.concat(prediction_frames, ignore_index=True)
    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(["weighted_score", "zone", "baseline"])
    by_zone = leaderboard.copy()
    by_hour_rows = []
    by_regime_rows = []
    selected: dict[str, str] = {}
    for zone in ZONES:
        selected[zone] = leaderboard.loc[leaderboard["zone"].eq(zone)].iloc[0]["baseline"]
        best_df = train.loc[train["zone"].eq(zone)].copy()
        best_df["prediction"] = predict_baseline(best_df, selected[zone])
        by_hour = score_dataframe(best_df, "price_eur_mwh", "prediction", ["hour_local"])
        by_hour["zone"] = zone
        by_hour["baseline"] = selected[zone]
        by_hour_rows.append(by_hour)
        for flag in ["is_low_residual_load_regime", "is_high_residual_load_regime", "is_high_wind_regime", "is_high_solar_regime", "is_negative_price_risk_regime"]:
            mask = best_df[flag].astype(bool) if flag in best_df.columns else pd.Series(False, index=best_df.index)
            if mask.any():
                row = {"zone": zone, "baseline": selected[zone], "regime": flag, "row_count": int(mask.sum()), **metric_row(best_df.loc[mask, "price_eur_mwh"], best_df.loc[mask, "prediction"])}
                by_regime_rows.append(row)

    fallback = _build_submission(eval_frames, train, selected)
    fallback_path = FALLBACK_OUTPUTS_DIR / f"{TEAM_NAME}_predictions_valid_fallback{suffix}.csv"
    fallback.to_csv(fallback_path, index=False)
    if not args.smoke:
        fallback.to_csv(FALLBACK_OUTPUTS_DIR / f"{TEAM_NAME}_predictions_valid_fallback.csv", index=False)

    leaderboard.to_csv(RESULTS_DIR / f"baseline_leaderboard{suffix}.csv", index=False)
    by_zone.to_csv(RESULTS_DIR / f"baseline_by_zone{suffix}.csv", index=False)
    pd.concat(by_hour_rows, ignore_index=True).to_csv(RESULTS_DIR / f"baseline_by_hour{suffix}.csv", index=False)
    pd.DataFrame(by_regime_rows).to_csv(RESULTS_DIR / f"baseline_by_regime{suffix}.csv", index=False)
    validation_predictions.to_csv(RESULTS_DIR / f"baseline_validation_predictions{suffix}.csv", index=False)
    report = {
        "smoke": args.smoke,
        "selected_baseline_by_zone": selected,
        "fallback_path": str(fallback_path),
        "rows": int(len(train)),
        "leaderboard_path": str(RESULTS_DIR / f"baseline_leaderboard{suffix}.csv"),
    }
    write_json(METADATA_DIR / f"baseline_report{suffix}.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

