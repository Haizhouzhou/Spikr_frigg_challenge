from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import DATA_DIR, FINAL_OUTPUTS_DIR, FALLBACK_OUTPUTS_DIR, METADATA_DIR, MODELS_DIR, OUTPUTS_DIR, RESULTS_DIR, TEAM_NAME, ZONES
from src.io.data_loaders import read_table
from src.io_utils import write_json
from src.models.baselines import predict_baseline, residual_interval
from src.validation.submission import EXPECTED_COLUMNS, expected_timestamp_strings, validate_submission


def _zone_key(zone: str) -> str:
    return "de_lu" if zone == "DE-LU" else "es"


def _load_eval(zone: str, smoke: bool) -> pd.DataFrame:
    suffix = "_smoke" if smoke else ""
    return read_table(DATA_DIR / f"eval_features_{_zone_key(zone)}{suffix}.parquet")


def _load_train(zone: str, smoke: bool) -> pd.DataFrame:
    suffix = "_smoke" if smoke else ""
    return read_table(DATA_DIR / f"model_matrix_all_days_{_zone_key(zone)}{suffix}.parquet")


def _selection(smoke: bool) -> dict:
    suffix = "_smoke" if smoke else ""
    path = MODELS_DIR / "final" / f"model_selection_report{suffix}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())["selected"]


def _lgbm_eval_prediction(zone: str, selected: dict, quantile: float, smoke: bool) -> pd.Series | None:
    suffix = "_smoke" if smoke else ""
    path = RESULTS_DIR / f"lgbm_eval_predictions{suffix}.csv"
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty:
        return None
    family = selected["candidate_family"]
    if family != "lgbm_delta":
        return None
    feature_set = selected.get("feature_set")
    mask = df["zone"].eq(zone) & df["feature_set"].eq(feature_set) & df["quantile"].astype(float).round(6).eq(round(float(quantile), 6))
    if not mask.any():
        return None
    return pd.to_numeric(df.loc[mask].sort_values("timestamp_utc")["prediction"], errors="coerce").reset_index(drop=True)


def _build_mode_csv(internal: pd.DataFrame, mode: str) -> pd.DataFrame:
    out = pd.DataFrame({"timestamp": expected_timestamp_strings(mode)})
    for zone in ZONES:
        zone_df = internal.loc[internal["zone"].eq(zone)].sort_values("timestamp_utc").reset_index(drop=True)
        out[f"{zone} p025"] = zone_df["p025"].round(2)
        out[f"{zone} p50"] = zone_df["p50"].round(2)
        out[f"{zone} p975"] = zone_df["p975"].round(2)
    out = out[EXPECTED_COLUMNS]
    validate_submission(out, mode)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final 24-hour Spikr predictions.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", default=None, help="Optional override, currently supports best_baseline.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    suffix = "_smoke" if args.smoke else ""
    FINAL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    internal_rows = []
    selected = _selection(args.smoke)
    latest_curve_rows = []
    for zone in ZONES:
        eval_df = _load_eval(zone, args.smoke)
        train_df = _load_train(zone, args.smoke)
        choice = selected[zone]
        if args.model == "best_baseline" or choice["candidate_family"] == "baseline":
            p50 = predict_baseline(eval_df, choice["candidate_name"]).reset_index(drop=True)
            lo_resid, hi_resid = residual_interval(train_df, choice["candidate_name"], zone)
            p025 = p50 + lo_resid
            p975 = p50 + hi_resid
            model_name = choice["candidate_name"]
        else:
            p50 = _lgbm_eval_prediction(zone, choice, float(choice.get("quantile", 0.45)), args.smoke)
            p025 = _lgbm_eval_prediction(zone, choice, 0.025, args.smoke)
            p975 = _lgbm_eval_prediction(zone, choice, 0.975, args.smoke)
            if p50 is None:
                p50 = predict_baseline(eval_df, "B4_robust_blended_transition_prior").reset_index(drop=True)
                model_name = "fallback_B4_after_missing_lgbm_eval"
            else:
                model_name = choice["candidate_name"]
            if p025 is None or p975 is None:
                lo_resid, hi_resid = residual_interval(train_df, "B4_robust_blended_transition_prior", zone)
                p025 = p50 + lo_resid
                p975 = p50 + hi_resid
        p025 = pd.concat([pd.Series(p025), pd.Series(p50)], axis=1).min(axis=1)
        p975 = pd.concat([pd.Series(p975), pd.Series(p50)], axis=1).max(axis=1)
        zone_internal = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(eval_df["timestamp_utc"], utc=True),
                "zone": zone,
                "p025": p025,
                "p50": p50,
                "p975": p975,
                "model_name": model_name,
                "q_star": choice.get("quantile", 0.45),
            }
        )
        internal_rows.append(zone_internal)
        latest_curve_rows.append(
            {
                "zone": zone,
                "latest_price_timestamp_utc_in_prices_file": str(pd.to_datetime(train_df["timestamp_utc"], utc=True).max()),
                "latest_legal_delivery_curve_used": eval_df["previous_known_curve_available"].astype(bool).all(),
                "previous_known_curve_available_at_utc": str(pd.to_datetime(eval_df.get("feature_available_at_utc"), utc=True).max()),
                "row_count_in_curve": int(eval_df["previous_known_curve_available"].astype(bool).sum()),
                "missing_hours": int((~eval_df["previous_known_curve_available"].astype(bool)).sum()),
                "whether_curve_reaches_expected_legal_latest_date": False,
                "note": "Current clean prices do not reach the expected final legal curve; final refresh should improve this if APIs succeed.",
            }
        )
    internal = pd.concat(internal_rows, ignore_index=True)
    internal["prediction_generated_at_utc"] = pd.Timestamp.now(tz="UTC").floor("s")
    internal.to_parquet(FINAL_OUTPUTS_DIR / f"internal_predictions{suffix}.parquet", index=False)

    statement = _build_mode_csv(internal, "statement_cest")
    sample = _build_mode_csv(internal, "sample_offset_compat")
    statement_path = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions_statement_cest{suffix}.csv"
    sample_path = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions_sample_offset_compat{suffix}.csv"
    primary_path = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions{suffix}.csv"
    statement.to_csv(statement_path, index=False)
    sample.to_csv(sample_path, index=False)
    statement.to_csv(primary_path, index=False)
    if not args.smoke:
        statement.to_csv(FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions.csv", index=False)
        statement.to_csv(DATA_DIR / "final_prediction_snapshot.csv", index=False)
    fallback_path = FALLBACK_OUTPUTS_DIR / f"{TEAM_NAME}_predictions_valid_fallback.csv"
    if not fallback_path.exists():
        statement.to_csv(fallback_path, index=False)
    write_json(FINAL_OUTPUTS_DIR / f"timestamp_mode_report{suffix}.json", {"primary_mode": "statement_cest", "generated_modes": ["statement_cest", "sample_offset_compat"], "values_shifted_between_modes": False})
    write_json(METADATA_DIR / f"final_prediction_report{suffix}.json", {"smoke": args.smoke, "primary_path": str(primary_path), "selected": selected})
    write_json(FINAL_OUTPUTS_DIR / f"latest_known_curve_report{suffix}.json", {"rows": latest_curve_rows})
    print(json.dumps({"primary_path": str(primary_path), "statement_path": str(statement_path), "sample_path": str(sample_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

