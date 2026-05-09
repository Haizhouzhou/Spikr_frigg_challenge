from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import ALL_QUANTILES, CENTRAL_QUANTILES, DATA_DIR, METADATA_DIR, MODELS_DIR, RESULTS_DIR, TAIL_QUANTILES, ZONES
from src.io.data_loaders import read_table
from src.io_utils import write_json
from src.models.lgbm_quantile import FEATURE_SETS, feature_columns_for_set, fit_quantile_model, lightgbm_available, predict_price, save_model
from src.validation.folds import add_validation_fold_flags, weighted_validation_score
from src.validation.scoring import metric_row, scoring_loss


def _zone_key(zone: str) -> str:
    return "de_lu" if zone == "DE-LU" else "es"


def _load_report(smoke: bool) -> dict:
    suffix = "_smoke" if smoke else ""
    return json.loads((DATA_DIR / "metadata" / f"model_matrix_report{suffix}.json").read_text())


def _load_matrix(zone: str, smoke: bool) -> pd.DataFrame:
    suffix = "_smoke" if smoke else ""
    return read_table(DATA_DIR / f"model_matrix_all_days_{_zone_key(zone)}{suffix}.parquet")


def _load_eval(zone: str, smoke: bool) -> pd.DataFrame:
    suffix = "_smoke" if smoke else ""
    return read_table(DATA_DIR / f"eval_features_{_zone_key(zone)}{suffix}.parquet")


def _validation_split(df: pd.DataFrame, smoke: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("timestamp_utc").copy()
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    cutoff = ts.max() - pd.Timedelta(days=5 if smoke else 90)
    train = df.loc[ts < cutoff].copy()
    valid = df.loc[ts >= cutoff].copy()
    if len(train) < 100 or len(valid) < 24:
        cut_idx = max(24, int(len(df) * 0.70))
        train = df.iloc[:cut_idx].copy()
        valid = df.iloc[cut_idx:].copy()
    return train, valid


def _fold_scores(valid: pd.DataFrame, pred_col: str) -> dict[str, float]:
    scored = add_validation_fold_flags(valid.copy())
    mapping = {
        "recent_spring_mondays": "fold_recent_spring_mondays",
        "recent_mondays": "fold_recent_mondays",
        "all_mondays": "fold_all_mondays",
        "rolling_all_days": "fold_rolling_all_days",
        "last_30_days": "fold_last_30_days",
    }
    scores = {}
    for label, col in mapping.items():
        mask = scored[col].astype(bool)
        scores[label] = scoring_loss(scored.loc[mask, "price_eur_mwh"], scored.loc[mask, pred_col]) if mask.any() else float("nan")
    scores["weighted_score"] = weighted_validation_score(scores)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM quantile q-sweep models.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-combos", type=int, default=None)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "lgbm").mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""

    if not lightgbm_available():
        report = {"status": "skipped", "reason": "lightgbm is not importable in this environment", "smoke": args.smoke}
        write_json(METADATA_DIR / f"lgbm_training_report{suffix}.json", report)
        pd.DataFrame().to_csv(RESULTS_DIR / f"lgbm_qsweep_leaderboard{suffix}.csv", index=False)
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    matrix_report = _load_report(args.smoke)
    all_features = matrix_report["feature_columns"]
    feature_sets = ["F2"] if args.smoke else list(FEATURE_SETS)
    quantiles = [0.45] if args.smoke else list(ALL_QUANTILES)
    combos = [(zone, feature_set, q) for zone in ZONES for feature_set in feature_sets for q in quantiles]
    combos = [combo for i, combo in enumerate(combos) if i % args.num_shards == args.shard_index]
    if args.max_combos is not None:
        combos = combos[: args.max_combos]

    leaderboard_rows = []
    validation_rows = []
    eval_rows = []
    registry = {"models": [], "smoke": args.smoke, "shard_index": args.shard_index, "num_shards": args.num_shards}
    for zone, feature_set, q in combos:
        df = _load_matrix(zone, args.smoke)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df["target_delta"] = pd.to_numeric(df["price_eur_mwh"], errors="coerce") - pd.to_numeric(df["previous_known_curve_same_local_hour_price"], errors="coerce")
        eval_df = _load_eval(zone, args.smoke)
        feature_cols = feature_columns_for_set(all_features, feature_set)
        train_df, valid_df = _validation_split(df, args.smoke)
        fit = fit_quantile_model(train_df, valid_df, feature_cols, q, target="delta", n_estimators=60 if args.smoke else 800, n_jobs=1 if args.smoke else -1)
        pred_valid = predict_price(fit.model, valid_df, feature_cols, target="delta")
        pred_eval = predict_price(fit.model, eval_df, feature_cols, target="delta")
        q_label = f"q{str(q).replace('.', '_')}"
        model_name = f"{_zone_key(zone)}_{feature_set}_{q_label}_delta"
        model_path = MODELS_DIR / "lgbm" / f"{model_name}{suffix}.txt"
        save_model(fit.model, model_path)
        valid_out = valid_df[["zone", "timestamp_utc", "price_eur_mwh"]].copy()
        valid_out["model_name"] = model_name
        valid_out["feature_set"] = feature_set
        valid_out["quantile"] = q
        valid_out["prediction"] = pred_valid
        validation_rows.append(valid_out)
        eval_out = eval_df[["zone", "timestamp_utc"]].copy()
        eval_out["model_name"] = model_name
        eval_out["feature_set"] = feature_set
        eval_out["quantile"] = q
        eval_out["prediction"] = pred_eval
        eval_rows.append(eval_out)
        scores = _fold_scores(valid_out, "prediction")
        row = {
            "zone": zone,
            "model_name": model_name,
            "feature_set": feature_set,
            "quantile": q,
            "model_path": str(model_path),
            "feature_count": len(feature_cols),
            **scores,
            **metric_row(valid_out["price_eur_mwh"], valid_out["prediction"]),
        }
        leaderboard_rows.append(row)
        registry["models"].append({**row, "feature_cols": feature_cols})

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(["weighted_score", "zone", "feature_set", "quantile"])
    leaderboard.to_csv(RESULTS_DIR / f"lgbm_qsweep_leaderboard{suffix}.csv", index=False)
    leaderboard.to_csv(RESULTS_DIR / f"lgbm_feature_set_ablation{suffix}.csv", index=False)
    if validation_rows:
        pd.concat(validation_rows, ignore_index=True).to_csv(RESULTS_DIR / f"lgbm_validation_predictions{suffix}.csv", index=False)
        by_zone_hour = pd.concat(validation_rows, ignore_index=True)
        by_zone_hour["hour_utc"] = pd.to_datetime(by_zone_hour["timestamp_utc"], utc=True).dt.hour
        by_zone_hour.to_csv(RESULTS_DIR / f"lgbm_by_zone_hour_regime{suffix}.csv", index=False)
    if eval_rows:
        pd.concat(eval_rows, ignore_index=True).to_csv(RESULTS_DIR / f"lgbm_eval_predictions{suffix}.csv", index=False)
    write_json(MODELS_DIR / "lgbm" / f"model_registry{suffix}.json", registry)
    report = {"status": "ok", "smoke": args.smoke, "trained_models": len(registry["models"]), "leaderboard_path": str(RESULTS_DIR / f"lgbm_qsweep_leaderboard{suffix}.csv")}
    write_json(METADATA_DIR / f"lgbm_training_report{suffix}.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
