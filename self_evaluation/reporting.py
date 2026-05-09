from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from self_evaluation.baselines import REGIME_COLUMNS
from self_evaluation.config import (
    DATA_DIR,
    FINAL_RECOMMENDATIONS,
    GLOBAL_FIGURES_DIR,
    GLOBAL_MODEL_SHEET_DIR,
    GLOBAL_REPORTS_DIR,
    GLOBAL_TABLES_DIR,
    MODEL_SHEET_DIR,
    OFFICIAL_TARGET_START_UTC,
    SELECTED_CONFIGS,
    WEATHER_MODES,
    ZONES,
    run_folds_dir,
    run_outputs_dir,
    run_windows_dir,
)
from self_evaluation.io import bool_series, load_all_matrices, read_csv_optional, write_json, write_text
from self_evaluation.metrics import metric_row, shape_metrics_24h


def generate_score_report(run_id: str, smoke: bool = False) -> dict:
    out_dir = run_outputs_dir(run_id)
    table_dir = out_dir / "tables"
    report_dir = out_dir / "reports"
    fig_dir = out_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    baseline_metrics = read_csv_optional(table_dir / "baseline_fold_metrics.csv")
    lgbm_metrics = read_csv_optional(table_dir / "lgbm_selected_fold_metrics.csv")
    baseline_pred = read_csv_optional(out_dir / "predictions" / "baseline_fold_predictions.csv")
    lgbm_pred = read_csv_optional(out_dir / "predictions" / "lgbm_selected_fold_predictions.csv")
    all_metrics = pd.concat([baseline_metrics, lgbm_metrics], ignore_index=True, sort=False)
    if not all_metrics.empty:
        all_metrics["diagnostic"] = bool_series(all_metrics["diagnostic"])
        all_metrics["leakage_check_pass"] = bool_series(all_metrics["leakage_check_pass"])
    all_metrics.to_csv(table_dir / "all_fold_metrics.csv", index=False)

    primary = (
        all_metrics.loc[bool_series(all_metrics["leakage_check_pass"]) & ~bool_series(all_metrics["diagnostic"])].copy()
        if not all_metrics.empty
        else pd.DataFrame()
    )
    primary_summary = _aggregate_primary(primary)
    primary_summary.to_csv(table_dir / "primary_evaluation_summary.csv", index=False)

    interval_checks = _interval_checks(primary_summary)
    interval_checks.to_csv(table_dir / "interval_checks.csv", index=False)
    regime_scores = _regime_scores(lgbm_pred)
    regime_scores.to_csv(table_dir / "key_regime_scores.csv", index=False)
    shape = _shape_plausibility(run_id, lgbm_pred, smoke)
    shape.to_csv(table_dir / "shape_plausibility.csv", index=False)
    analog = _analog_envelope(run_id, smoke)
    analog.to_csv(table_dir / "analog_envelope_plausibility.csv", index=False)

    gates = _gate_results(run_id, smoke, primary_summary, regime_scores, analog)
    gates.to_csv(table_dir / "gate_results.csv", index=False)
    recommendations = _recommendations(primary_summary, gates)
    recommendations.to_csv(table_dir / "zone_recommendations.csv", index=False)
    final_recommendation = _final_recommendation(recommendations)

    _plot_primary_summary(primary_summary, fig_dir / "primary_score_by_model.png")
    _plot_interval(interval_checks, fig_dir / "interval_coverage.png")
    _plot_shape(shape, fig_dir / "shape_plausibility.png")

    global_outputs = _write_global_outputs(
        run_id=run_id,
        smoke=smoke,
        baseline_metrics=baseline_metrics,
        lgbm_metrics=lgbm_metrics,
        baseline_pred=baseline_pred,
        lgbm_pred=lgbm_pred,
        all_metrics=all_metrics,
        primary_summary=primary_summary,
        interval_checks=interval_checks,
        regime_scores=regime_scores,
        shape=shape,
        analog=analog,
        gates=gates,
        recommendations=recommendations,
        final_recommendation=final_recommendation,
    )

    leakage_report = _leakage_report(run_id)
    write_text(report_dir / "leakage_report.md", leakage_report)
    write_text(report_dir / "self_evaluation_report.md", _self_eval_report(run_id, smoke, primary_summary, gates, recommendations, final_recommendation))
    write_text(report_dir / "recommendation.md", f"# Recommendation\n\nFinal recommendation: **{final_recommendation}**\n")
    report = {
        "run_id": run_id,
        "smoke": smoke,
        "final_recommendation": final_recommendation,
        "tables": {
            "primary_evaluation_summary": str(table_dir / "primary_evaluation_summary.csv"),
            "gate_results": str(table_dir / "gate_results.csv"),
            "zone_recommendations": str(table_dir / "zone_recommendations.csv"),
            "interval_checks": str(table_dir / "interval_checks.csv"),
            "shape_plausibility": str(table_dir / "shape_plausibility.csv"),
            "analog_envelope_plausibility": str(table_dir / "analog_envelope_plausibility.csv"),
        },
        "reports": {
            "self_evaluation_report": str(report_dir / "self_evaluation_report.md"),
            "leakage_report": str(report_dir / "leakage_report.md"),
            "recommendation": str(report_dir / "recommendation.md"),
        },
        "global_outputs": global_outputs,
    }
    write_json(out_dir / "score_report.json", report)
    return report


def generate_model_sheet(run_id: str) -> dict:
    out_dir = run_outputs_dir(run_id)
    table_dir = out_dir / "tables"
    MODEL_SHEET_DIR.mkdir(parents=True, exist_ok=True)
    primary = read_csv_optional(table_dir / "primary_evaluation_summary.csv")
    gates = read_csv_optional(table_dir / "gate_results.csv")
    recs = read_csv_optional(table_dir / "zone_recommendations.csv")

    selected_rows = [
        {
            "zone": cfg.zone,
            "model_family": cfg.model_family,
            "selected_feature_set": cfg.feature_set,
            "selected_quantile": cfg.quantile,
            "selected_model_name": cfg.model_name,
        }
        for cfg in SELECTED_CONFIGS.values()
    ]
    selected = pd.DataFrame(selected_rows)
    selected.to_csv(MODEL_SHEET_DIR / "selected_config_table.csv", index=False)
    gates.to_csv(MODEL_SHEET_DIR / "gates.csv", index=False)
    recs.to_csv(MODEL_SHEET_DIR / "recommendations.csv", index=False)
    feature_policy = pd.DataFrame(
        [
            {
                "weather_mode": "strict_no_weather",
                "policy": "Drops weather, weather proxies, weather regimes, and weather interaction columns before fold training/scoring.",
            },
            {
                "weather_mode": "weather_archive_assumption",
                "policy": "Retains forecast-like weather features and reports that historical weather availability comes from the May 2026 archive.",
            },
        ]
    )
    feature_policy.to_csv(MODEL_SHEET_DIR / "feature_policy.csv", index=False)

    lines = [
        "# Self-Evaluation Model Sheet",
        "",
        f"Run id: `{run_id}`",
        "",
        "## Selected Configs",
        "",
    ]
    for row in selected_rows:
        lines.append(f"- {row['zone']}: {row['model_family']} `{row['selected_model_name']}` ({row['selected_feature_set']}, q={row['selected_quantile']})")
    lines.extend(
        [
            "",
            "## Weather Modes",
            "",
            "- `strict_no_weather`: weather-derived columns are removed.",
            "- `weather_archive_assumption`: forecast-like weather columns are retained with the archive assumption disclosed.",
            "",
            "## Gates",
            "",
        ]
    )
    if gates.empty:
        lines.append("No gate results were available.")
    else:
        for _, row in gates.iterrows():
            lines.append(f"- {row['zone']} / {row['weather_mode']} / {row['gate']}: {row['status']}")
    if not recs.empty:
        final = _final_recommendation(recs)
        lines.extend(["", f"Final recommendation: **{final}**"])
    write_text(MODEL_SHEET_DIR / "model_sheet.md", "\n".join(lines) + "\n")
    GLOBAL_MODEL_SHEET_DIR.mkdir(parents=True, exist_ok=True)
    write_text(GLOBAL_MODEL_SHEET_DIR / "model_sheet_self_eval_summary.md", "\n".join(lines) + "\n")
    tables_payload = {
        "run_id": run_id,
        "selected_configs": selected_rows,
        "gates_path": str(MODEL_SHEET_DIR / "gates.csv"),
        "recommendations_path": str(MODEL_SHEET_DIR / "recommendations.csv"),
        "feature_policy_path": str(MODEL_SHEET_DIR / "feature_policy.csv"),
    }
    write_json(GLOBAL_MODEL_SHEET_DIR / "model_sheet_tables.json", tables_payload)
    write_text(
        GLOBAL_MODEL_SHEET_DIR / "model_sheet_tables.md",
        "# Model Sheet Tables\n\n"
        f"- Selected configs: `{MODEL_SHEET_DIR / 'selected_config_table.csv'}`\n"
        f"- Gates: `{MODEL_SHEET_DIR / 'gates.csv'}`\n"
        f"- Recommendations: `{MODEL_SHEET_DIR / 'recommendations.csv'}`\n"
        f"- Feature policy: `{MODEL_SHEET_DIR / 'feature_policy.csv'}`\n",
    )
    report = {
        "run_id": run_id,
        "model_sheet": str(MODEL_SHEET_DIR / "model_sheet.md"),
        "global_model_sheet_summary": str(GLOBAL_MODEL_SHEET_DIR / "model_sheet_self_eval_summary.md"),
        "selected_config_table": str(MODEL_SHEET_DIR / "selected_config_table.csv"),
        "gates": str(MODEL_SHEET_DIR / "gates.csv"),
        "feature_policy": str(MODEL_SHEET_DIR / "feature_policy.csv"),
    }
    write_json(MODEL_SHEET_DIR / "model_sheet_report.json", report)
    return report


def _write_global_outputs(
    run_id: str,
    smoke: bool,
    baseline_metrics: pd.DataFrame,
    lgbm_metrics: pd.DataFrame,
    baseline_pred: pd.DataFrame,
    lgbm_pred: pd.DataFrame,
    all_metrics: pd.DataFrame,
    primary_summary: pd.DataFrame,
    interval_checks: pd.DataFrame,
    regime_scores: pd.DataFrame,
    shape: pd.DataFrame,
    analog: pd.DataFrame,
    gates: pd.DataFrame,
    recommendations: pd.DataFrame,
    final_recommendation: str,
) -> dict[str, str]:
    for path in [GLOBAL_REPORTS_DIR, GLOBAL_TABLES_DIR, GLOBAL_FIGURES_DIR, GLOBAL_MODEL_SHEET_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    combined_pred = pd.concat([baseline_pred, lgbm_pred], ignore_index=True, sort=False)
    leaderboard = primary_summary.copy()
    leaderboard.to_csv(GLOBAL_TABLES_DIR / "self_eval_leaderboard.csv", index=False)
    primary_summary.to_csv(GLOBAL_TABLES_DIR / "self_eval_by_zone.csv", index=False)
    _score_by_window_set(all_metrics).to_csv(GLOBAL_TABLES_DIR / "self_eval_by_window_set.csv", index=False)
    _score_predictions_by_group(combined_pred, ["weather_mode", "zone", "model_family", "model_name", "hour_utc"]).to_csv(
        GLOBAL_TABLES_DIR / "self_eval_by_hour.csv", index=False
    )
    _score_regimes_for_all_predictions(combined_pred).to_csv(GLOBAL_TABLES_DIR / "self_eval_by_regime.csv", index=False)
    interval_checks.to_csv(GLOBAL_TABLES_DIR / "self_eval_interval_coverage.csv", index=False)
    _over_under_table(primary_summary).to_csv(GLOBAL_TABLES_DIR / "self_eval_over_under_prediction.csv", index=False)
    shape.to_csv(GLOBAL_TABLES_DIR / "self_eval_shape_metrics.csv", index=False)
    baseline_metrics.to_csv(GLOBAL_TABLES_DIR / "baseline_self_eval_scores.csv", index=False)
    lgbm_metrics.to_csv(GLOBAL_TABLES_DIR / "lgbm_causal_self_eval_scores.csv", index=False)

    final_json = _final_recommendation_payload(final_recommendation, recommendations, primary_summary, gates, analog)
    write_json(GLOBAL_REPORTS_DIR / "final_self_eval_recommendation.json", final_json)
    write_text(GLOBAL_REPORTS_DIR / "self_evaluation_report.md", _self_eval_report(run_id, smoke, primary_summary, gates, recommendations, final_recommendation))
    write_text(GLOBAL_REPORTS_DIR / "acceptable_range_assessment.md", _acceptable_range_assessment(primary_summary, interval_checks, analog))
    write_text(GLOBAL_REPORTS_DIR / "model_risk_assessment.md", _model_risk_assessment(final_json, gates, regime_scores))
    proposed_change_path = GLOBAL_REPORTS_DIR / "proposed_final_model_change.md"
    if final_json["requires_change_to_final_submission"]:
        write_text(proposed_change_path, _proposed_final_model_change(final_json, primary_summary))
    elif proposed_change_path.exists():
        proposed_change_path.unlink()

    _plot_leaderboard_by_window_set(all_metrics, GLOBAL_FIGURES_DIR / "leaderboard_by_window_set.png")
    _plot_pinball_by_hour(combined_pred, "DE-LU", GLOBAL_FIGURES_DIR / "pinball_by_hour_de_lu.png")
    _plot_pinball_by_hour(combined_pred, "ES", GLOBAL_FIGURES_DIR / "pinball_by_hour_es.png")
    _plot_bias_by_hour(combined_pred, GLOBAL_FIGURES_DIR / "bias_by_hour.png")
    _plot_interval_by_zone(interval_checks, GLOBAL_FIGURES_DIR / "interval_coverage_by_zone.png")
    _plot_actual_vs_predicted(lgbm_pred, "DE-LU", GLOBAL_FIGURES_DIR / "actual_vs_predicted_scatter_de_lu.png")
    _plot_actual_vs_predicted(lgbm_pred, "ES", GLOBAL_FIGURES_DIR / "actual_vs_predicted_scatter_es.png")
    _plot_example_windows(lgbm_pred, GLOBAL_FIGURES_DIR / "example_challenge_like_windows.png")
    _plot_final_eval_vs_analogs(analog, GLOBAL_FIGURES_DIR / "final_eval_forecast_vs_historical_analogs.png")
    _plot_over_under(primary_summary, GLOBAL_FIGURES_DIR / "overprediction_underprediction_balance.png")

    return {
        "reports_dir": str(GLOBAL_REPORTS_DIR),
        "tables_dir": str(GLOBAL_TABLES_DIR),
        "figures_dir": str(GLOBAL_FIGURES_DIR),
        "recommendation_json": str(GLOBAL_REPORTS_DIR / "final_self_eval_recommendation.json"),
    }


def _score_by_window_set(all_metrics: pd.DataFrame) -> pd.DataFrame:
    if all_metrics.empty:
        return pd.DataFrame()
    group_cols = ["weather_mode", "zone", "model_family", "model_name", "window_set"]
    numeric = ["pinball_q045", "mae", "rmse", "bias", "overprediction_frequency", "interval_coverage", "row_count"]
    return all_metrics.groupby(group_cols, dropna=False)[[col for col in numeric if col in all_metrics.columns]].mean(numeric_only=True).reset_index()


def _score_predictions_by_group(predictions: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    work = predictions.loc[bool_series(predictions["leakage_check_pass"]) & ~bool_series(predictions["diagnostic"])].copy()
    rows = []
    for keys, grp in work.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(metric_row(grp["actual"], grp["prediction"]))
        rows.append(row)
    return pd.DataFrame(rows)


def _score_regimes_for_all_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    work = predictions.loc[bool_series(predictions["leakage_check_pass"]) & ~bool_series(predictions["diagnostic"])].copy()
    rows = []
    for regime in [col for col in REGIME_COLUMNS if col in work.columns]:
        mask = bool_series(work[regime])
        if not mask.any():
            continue
        for keys, grp in work.loc[mask].groupby(["weather_mode", "zone", "model_family", "model_name"], dropna=False):
            row = dict(zip(["weather_mode", "zone", "model_family", "model_name"], keys))
            row["regime"] = regime
            row.update(metric_row(grp["actual"], grp["prediction"]))
            rows.append(row)
    return pd.DataFrame(rows)


def _over_under_table(primary_summary: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "weather_mode",
        "zone",
        "model_family",
        "model_name",
        "bias",
        "overprediction_frequency",
        "underprediction_frequency",
        "pinball_q045",
    ]
    return primary_summary[[col for col in cols if col in primary_summary.columns]].copy() if not primary_summary.empty else pd.DataFrame()


def _final_recommendation_payload(
    final_recommendation: str,
    recommendations: pd.DataFrame,
    primary_summary: pd.DataFrame,
    gates: pd.DataFrame,
    analog: pd.DataFrame,
) -> dict:
    primary_weather_mode = "strict_no_weather"
    primary_recs = recommendations.loc[recommendations["weather_mode"].eq(primary_weather_mode)].copy() if not recommendations.empty else pd.DataFrame()
    baseline_comparison = {}
    for zone in ZONES:
        row = primary_recs.loc[primary_recs["zone"].eq(zone)].head(1)
        baseline_comparison[zone] = {
            "lgbm_score": None if row.empty or pd.isna(row["lgbm_score"].iloc[0]) else float(row["lgbm_score"].iloc[0]),
            "best_baseline_score": None if row.empty or pd.isna(row["best_baseline_score"].iloc[0]) else float(row["best_baseline_score"].iloc[0]),
            "best_baseline": None if row.empty else row["best_baseline"].iloc[0],
            "decision": "UNKNOWN" if row.empty else row["zone_decision"].iloc[0],
        }
    risk_flags = sorted(set(gates.loc[gates["status"].eq("fail"), "gate"].astype(str))) if not gates.empty else ["no_gates_available"]
    de_lu_decision = baseline_comparison["DE-LU"]["decision"]
    es_decision = baseline_comparison["ES"]["decision"]
    requires_change = final_recommendation in {
        "SWITCH_DE_LU_TO_BASELINE",
        "SWITCH_ES_TO_BASELINE",
        "SWITCH_BOTH_TO_BASELINE",
        "USE_ZONE_SPECIFIC_BLEND",
    }
    return {
        "recommendation": final_recommendation,
        "reason": _recommendation_reason(final_recommendation, baseline_comparison, risk_flags),
        "de_lu_decision": de_lu_decision,
        "es_decision": es_decision,
        "primary_weather_mode": primary_weather_mode,
        "baseline_comparison": baseline_comparison,
        "risk_flags": risk_flags,
        "requires_change_to_final_submission": requires_change,
        "suggested_next_action": _suggested_next_action(final_recommendation),
    }


def _recommendation_reason(final_recommendation: str, baseline_comparison: dict, risk_flags: list[str]) -> str:
    if final_recommendation == "KEEP_FINAL_LGBM_MODELS":
        return "Selected LightGBM configurations beat the best baseline under the primary weather mode and no blocking risk gate failed."
    if final_recommendation == "KEEP_PACKAGE_BUT_IMPROVE_INTERVALS":
        return "Point forecasts are acceptable, but interval coverage failed the credibility gate."
    if final_recommendation == "USE_ZONE_SPECIFIC_BLEND":
        return "LightGBM point scores are competitive enough to retain, but one or more risk gates favor blending with a robust baseline."
    if final_recommendation == "REQUIRE_FINAL_REFRESH_BEFORE_DECISION":
        return "Leakage or missing-score gates prevent a trustworthy acceptance decision."
    return "Under the primary strict-no-weather interpretation, at least one selected LightGBM zone did not beat the best transition or curve baseline."


def _suggested_next_action(final_recommendation: str) -> str:
    if final_recommendation == "KEEP_FINAL_LGBM_MODELS":
        return "Keep the submitted package unchanged and use this self-evaluation as model-sheet support."
    if final_recommendation == "KEEP_PACKAGE_BUT_IMPROVE_INTERVALS":
        return "Keep point forecasts unchanged; improve interval construction in a future refresh before relying on uncertainty bands."
    if final_recommendation == "REQUIRE_FINAL_REFRESH_BEFORE_DECISION":
        return "Run a final Saturday refresh and rerun this self-evaluation before deciding."
    return "Review the proposed final model change report; do not alter final artifacts until explicitly approved."


def _acceptable_range_assessment(primary_summary: pd.DataFrame, interval_checks: pd.DataFrame, analog: pd.DataFrame) -> str:
    lines = ["# Acceptable Range Assessment", ""]
    if interval_checks.empty:
        lines.append("No interval checks were available.")
    else:
        for _, row in interval_checks.iterrows():
            if row.get("model_family") == "lgbm_delta_retrained":
                lines.append(
                    f"- {row['weather_mode']} / {row['zone']} / {row['model_name']}: coverage={row['interval_coverage']:.3f}, mean width={row['interval_width_mean']:.2f}"
                )
    if analog.empty:
        lines.append("- Analog-envelope assessment was unavailable.")
    else:
        for _, row in analog.iterrows():
            lines.append(f"- {row['zone']} final p50 within analog min/max envelope share: {row['within_envelope_share']:.3f}")
    return "\n".join(lines) + "\n"


def _model_risk_assessment(final_json: dict, gates: pd.DataFrame, regime_scores: pd.DataFrame) -> str:
    lines = ["# Model Risk Assessment", "", f"Final recommendation: `{final_json['recommendation']}`", ""]
    if gates.empty:
        lines.append("No gate table was available.")
    else:
        failed = gates.loc[gates["status"].eq("fail")]
        if failed.empty:
            lines.append("No gates failed.")
        else:
            lines.append("Failed gates:")
            for _, row in failed.iterrows():
                lines.append(f"- {row['weather_mode']} / {row['zone']} / {row['gate']}: observed={row['observed']}, threshold={row['threshold']}")
    if regime_scores.empty:
        lines.append("")
        lines.append("No key-regime LightGBM scores were available.")
    return "\n".join(lines) + "\n"


def _proposed_final_model_change(final_json: dict, primary_summary: pd.DataFrame) -> str:
    lines = ["# Proposed Final Model Change", "", "No final artifact has been modified.", ""]
    for zone, key in [("DE-LU", "de_lu_decision"), ("ES", "es_decision")]:
        decision = final_json[key]
        if decision in {"SWITCH_TO_BASELINE", "BLEND_WITH_BASELINE"}:
            zone_rows = primary_summary.loc[primary_summary["weather_mode"].eq(final_json["primary_weather_mode"]) & primary_summary["zone"].eq(zone)]
            best_baseline = zone_rows.loc[zone_rows["model_family"].eq("baseline")].sort_values("pinball_q045").head(1)
            lgbm = zone_rows.loc[zone_rows["model_family"].eq("lgbm_delta_retrained")].sort_values("pinball_q045").head(1)
            baseline_name = best_baseline["model_name"].iloc[0] if not best_baseline.empty else "best validated baseline"
            lgbm_score = lgbm["pinball_q045"].iloc[0] if not lgbm.empty else "unavailable"
            baseline_score = best_baseline["pinball_q045"].iloc[0] if not best_baseline.empty else "unavailable"
            if decision == "BLEND_WITH_BASELINE":
                proposed = f"zone-specific blend of `{SELECTED_CONFIGS[zone].model_name}` with baseline anchor `{baseline_name}`"
                risk = (
                    "a blend may reduce analog-envelope and shape risk, but can dilute the selected LightGBM model's "
                    "historical fold advantage over the baseline."
                )
            else:
                proposed = f"`{baseline_name}`"
                risk = "switching to the baseline reduces model complexity, but may lose nonlinear weather/regime adaptation."
            lines.extend(
                [
                    f"## {zone}",
                    "",
                    f"Current model: `{SELECTED_CONFIGS[zone].model_name}`",
                    f"Proposed replacement/change: {proposed}",
                    f"Evidence: LightGBM pinball `{lgbm_score}` vs baseline `{baseline_score}` under `{final_json['primary_weather_mode']}`; risk gates: `{', '.join(final_json.get('risk_flags', [])) or 'none'}`.",
                    f"Expected risk: {risk}",
                    "",
                ]
            )
    lines.extend(
        [
            "Command that would regenerate final predictions after an explicit user-approved code change:",
            "",
            "```bash",
            "python -m src.scripts.23_build_submission_package",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def _aggregate_primary(primary: pd.DataFrame) -> pd.DataFrame:
    if primary.empty:
        return pd.DataFrame()
    group_cols = ["weather_mode", "zone", "model_family", "model_name"]
    for optional in ["estimator_backend", "estimator_library", "estimator_version", "require_lightgbm", "feature_set", "q_star"]:
        if optional in primary.columns:
            group_cols.append(optional)
    numeric_cols = [
        "pinball_q045",
        "mae",
        "rmse",
        "bias",
        "overprediction_frequency",
        "underprediction_frequency",
        "interval_coverage",
        "interval_width_mean",
        "row_count",
    ]
    agg = primary.groupby(group_cols, dropna=False)[[col for col in numeric_cols if col in primary.columns]].mean(numeric_only=True).reset_index()
    counts = primary.groupby(group_cols, dropna=False).agg(primary_fold_count=("window_id", "nunique")).reset_index()
    return agg.merge(counts, on=group_cols, how="left").sort_values(["weather_mode", "zone", "pinball_q045", "model_family"])


def _interval_checks(primary_summary: pd.DataFrame) -> pd.DataFrame:
    if primary_summary.empty:
        return pd.DataFrame()
    cols = ["weather_mode", "zone", "model_family", "model_name", "interval_coverage", "interval_width_mean"]
    return primary_summary[[col for col in cols if col in primary_summary.columns]].copy()


def _regime_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    work = predictions.loc[bool_series(predictions["leakage_check_pass"]) & ~bool_series(predictions["diagnostic"])].copy()
    rows = []
    for regime in [col for col in REGIME_COLUMNS if col in work.columns]:
        mask = bool_series(work[regime])
        if not mask.any():
            continue
        for keys, grp in work.loc[mask].groupby(["weather_mode", "zone", "model_name"], dropna=False):
            row = dict(zip(["weather_mode", "zone", "model_name"], keys))
            row["regime"] = regime
            row.update(metric_row(grp["actual"], grp["prediction"]))
            rows.append(row)
    return pd.DataFrame(rows)


def _shape_plausibility(run_id: str, lgbm_pred: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    rows = []
    if not lgbm_pred.empty:
        work = lgbm_pred.loc[bool_series(lgbm_pred["leakage_check_pass"]) & ~bool_series(lgbm_pred["diagnostic"])].copy()
        for keys, grp in work.groupby(["weather_mode", "zone", "model_name", "window_id"], dropna=False):
            row = dict(zip(["weather_mode", "zone", "model_name", "window_id"], keys))
            row["series_type"] = "fold_prediction"
            row.update(shape_metrics_24h(grp, "prediction"))
            rows.append(row)
    official = _official_snapshot_long()
    for keys, grp in official.groupby(["zone"], dropna=False):
        zone = keys[0] if isinstance(keys, tuple) else keys
        row = {"weather_mode": "official_submission", "zone": str(zone), "model_name": "final_prediction_snapshot", "window_id": "2026-05-11", "series_type": "official_p50"}
        row.update(shape_metrics_24h(grp, "p50"))
        rows.append(row)
    return pd.DataFrame(rows)


def _official_snapshot_long() -> pd.DataFrame:
    snapshot_path = DATA_DIR / "final_prediction_snapshot.csv"
    rows = []
    if not snapshot_path.exists():
        return pd.DataFrame(columns=["timestamp_utc", "zone", "p50", "p025", "p975"])
    snap = pd.read_csv(snapshot_path)
    timestamps = pd.to_datetime(snap["timestamp"], utc=True, errors="coerce")
    for zone in ZONES:
        rows.append(
            pd.DataFrame(
                {
                    "timestamp_utc": timestamps,
                    "zone": zone,
                    "p025": pd.to_numeric(snap[f"{zone} p025"], errors="coerce"),
                    "p50": pd.to_numeric(snap[f"{zone} p50"], errors="coerce"),
                    "p975": pd.to_numeric(snap[f"{zone} p975"], errors="coerce"),
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _analog_envelope(run_id: str, smoke: bool) -> pd.DataFrame:
    windows_path = run_windows_dir(run_id) / "self_eval_windows.parquet"
    if not windows_path.exists():
        return pd.DataFrame()
    windows = pd.read_parquet(windows_path)
    analog_window_sets = {
        "analog_eval_features",
        "closest_weather_analogs_to_official_eval",
        "closest_previous_curve_analogs_to_official_eval",
    }
    analog = windows.loc[windows["window_set"].isin(analog_window_sets)].copy()
    if analog.empty:
        return pd.DataFrame()
    matrices = load_all_matrices(smoke=smoke)
    official = _official_snapshot_long()
    rows = []
    for zone in ZONES:
        hist = matrices[zone].copy()
        hist["target_day_utc"] = pd.to_datetime(hist["target_day_utc"], utc=True, errors="coerce")
        selected_days = pd.to_datetime(analog["target_start_utc"], utc=True, errors="coerce")
        hist = hist.loc[hist["target_day_utc"].isin(selected_days)].copy()
        if hist.empty:
            continue
        envelope = hist.groupby("hour_utc").agg(
            analog_actual_min=("price_eur_mwh", "min"),
            analog_actual_p10=("price_eur_mwh", lambda s: s.quantile(0.10)),
            analog_actual_p90=("price_eur_mwh", lambda s: s.quantile(0.90)),
            analog_actual_max=("price_eur_mwh", "max"),
            analog_days=("target_day_utc", "nunique"),
        ).reset_index()
        off = official.loc[official["zone"].eq(zone)].copy()
        off["hour_utc"] = pd.to_datetime(off["timestamp_utc"], utc=True, errors="coerce").dt.hour
        merged = off.merge(envelope, on="hour_utc", how="left")
        merged["within_min_max_envelope"] = merged["p50"].between(merged["analog_actual_min"], merged["analog_actual_max"])
        rows.append(merged)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    summary = out.groupby("zone").agg(
        within_envelope_share=("within_min_max_envelope", "mean"),
        analog_days=("analog_days", "max"),
        p50_min=("p50", "min"),
        p50_max=("p50", "max"),
        analog_min=("analog_actual_min", "min"),
        analog_max=("analog_actual_max", "max"),
    ).reset_index()
    summary["weather_mode"] = "official_submission"
    return summary


def _gate_results(run_id: str, smoke: bool, primary_summary: pd.DataFrame, regime_scores: pd.DataFrame, analog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fold_index_path = run_folds_dir(run_id) / "fold_index.csv"
    fold_index = read_csv_optional(fold_index_path)
    leakage_pass = bool(fold_index.empty or bool_series(fold_index["leakage_check_pass"]).all())
    min_folds = 1 if smoke else 5
    for weather_mode in WEATHER_MODES:
        for zone in ZONES:
            zone_summary = primary_summary.loc[primary_summary["weather_mode"].eq(weather_mode) & primary_summary["zone"].eq(zone)] if not primary_summary.empty else pd.DataFrame()
            baseline = zone_summary.loc[zone_summary["model_family"].eq("baseline")].sort_values("pinball_q045").head(1)
            lgbm = zone_summary.loc[zone_summary["model_family"].eq("lgbm_delta_retrained")].sort_values("pinball_q045").head(1)
            baseline_score = float(baseline["pinball_q045"].iloc[0]) if not baseline.empty else np.nan
            lgbm_score = float(lgbm["pinball_q045"].iloc[0]) if not lgbm.empty else np.nan
            rows.append(_gate_row(weather_mode, zone, "baseline_comparison", np.isfinite(lgbm_score) and np.isfinite(baseline_score) and lgbm_score <= baseline_score, lgbm_score, baseline_score))
            fold_count = int(lgbm["primary_fold_count"].iloc[0]) if not lgbm.empty and "primary_fold_count" in lgbm.columns else 0
            rows.append(_gate_row(weather_mode, zone, "zone_robustness", fold_count >= min_folds and np.isfinite(lgbm_score), fold_count, min_folds))
            over = float(lgbm["overprediction_frequency"].iloc[0]) if not lgbm.empty else np.nan
            rows.append(_gate_row(weather_mode, zone, "overprediction_control", np.isfinite(over) and over <= 0.60, over, 0.60))
            coverage = float(lgbm["interval_coverage"].iloc[0]) if not lgbm.empty else np.nan
            coverage_threshold = 0.70 if smoke else 0.80
            rows.append(_gate_row(weather_mode, zone, "interval_coverage", np.isfinite(coverage) and coverage >= coverage_threshold, coverage, coverage_threshold))
            reg = regime_scores.loc[regime_scores["weather_mode"].eq(weather_mode) & regime_scores["zone"].eq(zone)] if not regime_scores.empty else pd.DataFrame()
            rows.append(_gate_row(weather_mode, zone, "key_regimes", not reg.empty and pd.to_numeric(reg["pinball_q045"], errors="coerce").notna().any(), len(reg), 1))
            analog_row = analog.loc[analog["zone"].eq(zone)].head(1) if not analog.empty else pd.DataFrame()
            share = float(analog_row["within_envelope_share"].iloc[0]) if not analog_row.empty else np.nan
            rows.append(_gate_row(weather_mode, zone, "analog_envelope_plausibility", np.isfinite(share) and share >= 0.50, share, 0.50))
            rows.append(_gate_row(weather_mode, zone, "leakage_failures", leakage_pass, int(not leakage_pass), 0))
    return pd.DataFrame(rows)


def _gate_row(weather_mode: str, zone: str, gate: str, passed: bool, observed, threshold) -> dict:
    return {
        "weather_mode": weather_mode,
        "zone": zone,
        "gate": gate,
        "status": "pass" if bool(passed) else "fail",
        "observed": observed,
        "threshold": threshold,
    }


def _recommendations(primary_summary: pd.DataFrame, gates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for weather_mode in WEATHER_MODES:
        for zone in ZONES:
            zone_summary = primary_summary.loc[primary_summary["weather_mode"].eq(weather_mode) & primary_summary["zone"].eq(zone)] if not primary_summary.empty else pd.DataFrame()
            baseline = zone_summary.loc[zone_summary["model_family"].eq("baseline")].sort_values("pinball_q045").head(1)
            lgbm = zone_summary.loc[zone_summary["model_family"].eq("lgbm_delta_retrained")].sort_values("pinball_q045").head(1)
            zone_gates = gates.loc[gates["weather_mode"].eq(weather_mode) & gates["zone"].eq(zone)]
            failed = set(zone_gates.loc[zone_gates["status"].eq("fail"), "gate"])
            if "leakage_failures" in failed:
                rec = "REQUIRE_FINAL_REFRESH_BEFORE_DECISION"
                zone_decision = "REQUIRE_REFRESH"
            elif lgbm.empty:
                rec = "SWITCH_TO_BASELINE"
                zone_decision = "SWITCH_TO_BASELINE"
            elif not baseline.empty and float(lgbm["pinball_q045"].iloc[0]) > float(baseline["pinball_q045"].iloc[0]):
                rec = "SWITCH_TO_BASELINE"
                zone_decision = "SWITCH_TO_BASELINE"
            elif "interval_coverage" in failed:
                rec = "KEEP_PACKAGE_BUT_IMPROVE_INTERVALS"
                zone_decision = "KEEP_LGBM_IMPROVE_INTERVALS"
            elif failed & {"overprediction_control", "key_regimes", "analog_envelope_plausibility"}:
                rec = "USE_ZONE_SPECIFIC_BLEND"
                zone_decision = "BLEND_WITH_BASELINE"
            else:
                rec = "KEEP_LGBM"
                zone_decision = "KEEP_LGBM"
            rows.append(
                {
                    "weather_mode": weather_mode,
                    "zone": zone,
                    "recommendation": rec,
                    "zone_decision": zone_decision,
                    "lgbm_score": float(lgbm["pinball_q045"].iloc[0]) if not lgbm.empty else np.nan,
                    "best_baseline_score": float(baseline["pinball_q045"].iloc[0]) if not baseline.empty else np.nan,
                    "best_baseline": baseline["model_name"].iloc[0] if not baseline.empty else None,
                    "failed_gates": ",".join(sorted(failed)),
                }
            )
    return pd.DataFrame(rows)


def _final_recommendation(recommendations: pd.DataFrame) -> str:
    if recommendations.empty:
        return "REQUIRE_FINAL_REFRESH_BEFORE_DECISION"
    primary = recommendations.loc[recommendations["weather_mode"].eq("strict_no_weather")].copy()
    if primary.empty:
        primary = recommendations.copy()
    if primary["recommendation"].eq("REQUIRE_FINAL_REFRESH_BEFORE_DECISION").any():
        return "REQUIRE_FINAL_REFRESH_BEFORE_DECISION"
    if primary["recommendation"].eq("KEEP_PACKAGE_BUT_IMPROVE_INTERVALS").any():
        return "KEEP_PACKAGE_BUT_IMPROVE_INTERVALS"
    switch_zones = set(primary.loc[primary["zone_decision"].eq("SWITCH_TO_BASELINE"), "zone"])
    if switch_zones == set(ZONES):
        return "SWITCH_BOTH_TO_BASELINE"
    if switch_zones == {"DE-LU"}:
        return "SWITCH_DE_LU_TO_BASELINE"
    if switch_zones == {"ES"}:
        return "SWITCH_ES_TO_BASELINE"
    if primary["recommendation"].eq("USE_ZONE_SPECIFIC_BLEND").any():
        return "USE_ZONE_SPECIFIC_BLEND"
    return "KEEP_FINAL_LGBM_MODELS"


def _leakage_report(run_id: str) -> str:
    fold_index = read_csv_optional(run_folds_dir(run_id) / "fold_index.csv")
    if fold_index.empty:
        return "# Leakage Report\n\nNo folds were built.\n"
    failures = fold_index.loc[~bool_series(fold_index["leakage_check_pass"])]
    lines = ["# Leakage Report", ""]
    lines.append(f"Fold count: {len(fold_index)}")
    lines.append(f"Leakage-check failures: {len(failures)}")
    lines.append("")
    lines.append("Rules checked: official target date excluded, as-of before target, train timestamps and labels before as-of, 24 validation hours, no label features, no Electricity Maps columns/paths, and weather-mode filtering.")
    return "\n".join(lines) + "\n"


def _self_eval_report(run_id: str, smoke: bool, primary_summary: pd.DataFrame, gates: pd.DataFrame, recommendations: pd.DataFrame, final_recommendation: str) -> str:
    lines = [
        "# Self-Evaluation Report",
        "",
        f"Run id: `{run_id}`",
        f"Smoke mode: `{smoke}`",
        "",
        "This package reads existing `data/` matrices and writes only under `self_evaluation/`. It does not call live APIs or mutate `outputs/final/`.",
        "",
        "Weather modes are reported separately: `strict_no_weather` removes weather-derived columns, while `weather_archive_assumption` retains forecast-like weather features and discloses the May 2026 archive assumption.",
        "",
        "Primary tables exclude diagnostic stress windows and any fold failing leakage checks. Actual-price-selected stress windows are diagnostic only.",
        "",
        "## Selected Configs",
        "",
    ]
    for cfg in SELECTED_CONFIGS.values():
        lines.append(f"- {cfg.zone}: `{cfg.model_name}` using `{cfg.feature_set}` at q={cfg.quantile}")
    lines.extend(["", "## Primary Scores", ""])
    if "estimator_backend" in primary_summary.columns and primary_summary["estimator_backend"].astype(str).str.contains("sklearn_quantile_fallback").any():
        lines.append("Warning: sklearn fallback rows are diagnostic only and are not true LightGBM causal evaluation.")
        lines.append("")
    if primary_summary.empty:
        lines.append("No primary scores were available.")
    else:
        for _, row in primary_summary.iterrows():
            lines.append(
                f"- {row['weather_mode']} / {row['zone']} / {row['model_name']}: pinball={row['pinball_q045']:.4f}, MAE={row['mae']:.4f}, folds={int(row['primary_fold_count'])}"
            )
    lines.extend(["", "## Gates", ""])
    if gates.empty:
        lines.append("No gates were available.")
    else:
        for _, row in gates.iterrows():
            lines.append(f"- {row['weather_mode']} / {row['zone']} / {row['gate']}: {row['status']} (observed={row['observed']}, threshold={row['threshold']})")
    lines.extend(["", "## Required Answers", ""])
    primary_mode = "strict_no_weather"
    primary_gates = gates.loc[gates["weather_mode"].eq(primary_mode)] if not gates.empty else pd.DataFrame()
    for question, gate_name in [
        ("Does the selected LightGBM approach beat the best transition baseline on target-like windows?", "baseline_comparison"),
        ("Does it control overprediction under q=0.45?", "overprediction_control"),
        ("Are intervals credible?", "interval_coverage"),
        ("Is the final eval forecast shape inside the historical analog envelope?", "analog_envelope_plausibility"),
    ]:
        statuses = primary_gates.loc[primary_gates["gate"].eq(gate_name), "status"].tolist() if not primary_gates.empty else []
        answer = "yes" if statuses and all(status == "pass" for status in statuses) else "no"
        lines.append(f"- {question} {answer}.")
    for zone in ZONES:
        zone_gates = primary_gates.loc[primary_gates["zone"].eq(zone)] if not primary_gates.empty else pd.DataFrame()
        baseline_ok = not zone_gates.empty and zone_gates.loc[zone_gates["gate"].eq("baseline_comparison"), "status"].eq("pass").any()
        lines.append(f"- Does LightGBM beat baselines for {zone}? {'yes' if baseline_ok else 'no'}.")
    lines.append(f"- Primary weather mode for interpretation: `{primary_mode}`.")
    lines.append("- Stability is reported by window set in `self_evaluation/outputs/tables/self_eval_by_window_set.csv`, including recent Mondays, spring Mondays, closest analogs, and stress windows where present.")
    lines.append("- Final submission artifacts are not modified by this report.")
    lines.extend(["", "## Recommendation", "", f"Final recommendation: **{final_recommendation}**"])
    if final_recommendation not in FINAL_RECOMMENDATIONS:
        raise ValueError(f"Invalid final recommendation {final_recommendation}")
    return "\n".join(lines) + "\n"


def _plot_primary_summary(primary_summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    if primary_summary.empty:
        ax.text(0.5, 0.5, "No primary scores", ha="center", va="center")
        ax.axis("off")
    else:
        work = primary_summary.copy()
        work["label"] = work["weather_mode"] + "\n" + work["zone"] + "\n" + work["model_name"]
        ax.bar(np.arange(len(work)), work["pinball_q045"])
        ax.set_xticks(np.arange(len(work)))
        ax.set_xticklabels(work["label"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Pinball q=0.45")
        ax.set_title("Primary Fold Scores")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_interval(interval_checks: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    if interval_checks.empty:
        ax.text(0.5, 0.5, "No interval checks", ha="center", va="center")
        ax.axis("off")
    else:
        work = interval_checks.copy()
        work["label"] = work["weather_mode"] + "\n" + work["zone"] + "\n" + work["model_name"]
        ax.bar(np.arange(len(work)), work["interval_coverage"])
        ax.set_ylim(0, 1)
        ax.set_xticks(np.arange(len(work)))
        ax.set_xticklabels(work["label"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Coverage")
        ax.set_title("Interval Coverage")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_shape(shape: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    if shape.empty:
        ax.text(0.5, 0.5, "No shape rows", ha="center", va="center")
        ax.axis("off")
    else:
        work = shape.groupby(["series_type", "zone"], dropna=False)["peak_to_trough"].mean().reset_index()
        work["label"] = work["series_type"].astype(str) + "\n" + work["zone"].astype(str)
        ax.bar(np.arange(len(work)), work["peak_to_trough"])
        ax.set_xticks(np.arange(len(work)))
        ax.set_xticklabels(work["label"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Peak to trough")
        ax.set_title("24h Shape Plausibility")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_leaderboard_by_window_set(all_metrics: pd.DataFrame, path: Path) -> None:
    data = _score_by_window_set(all_metrics)
    _simple_bar_plot(data, path, "window_set", "pinball_q045", "Pinball by Window Set")


def _plot_pinball_by_hour(predictions: pd.DataFrame, zone: str, path: Path) -> None:
    data = _score_predictions_by_group(
        predictions.loc[predictions.get("zone", pd.Series(dtype=str)).eq(zone)].copy(),
        ["weather_mode", "model_family", "model_name", "hour_utc"],
    )
    _simple_line_plot(data, path, "hour_utc", "pinball_q045", f"Pinball by Hour {zone}")


def _plot_bias_by_hour(predictions: pd.DataFrame, path: Path) -> None:
    data = _score_predictions_by_group(predictions, ["weather_mode", "zone", "model_family", "model_name", "hour_utc"])
    _simple_line_plot(data, path, "hour_utc", "bias", "Bias by Hour")


def _plot_interval_by_zone(interval_checks: pd.DataFrame, path: Path) -> None:
    _simple_bar_plot(interval_checks, path, "zone", "interval_coverage", "Interval Coverage by Zone")


def _plot_actual_vs_predicted(predictions: pd.DataFrame, zone: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    work = predictions.loc[predictions.get("zone", pd.Series(dtype=str)).eq(zone)].copy() if not predictions.empty else pd.DataFrame()
    if work.empty:
        ax.text(0.5, 0.5, f"No data for {zone}", ha="center", va="center")
        ax.axis("off")
    else:
        ax.scatter(work["actual"], work["prediction"], s=10, alpha=0.5)
        lo = float(np.nanmin([work["actual"].min(), work["prediction"].min()]))
        hi = float(np.nanmax([work["actual"].max(), work["prediction"].max()]))
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"Actual vs Predicted {zone}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_example_windows(predictions: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    if predictions.empty:
        ax.text(0.5, 0.5, "No example windows", ha="center", va="center")
        ax.axis("off")
    else:
        work = predictions.sort_values(["zone", "weather_mode", "window_id", "timestamp_utc"]).groupby(["zone", "weather_mode", "window_id"], dropna=False).head(24)
        for label, grp in work.groupby(["zone", "weather_mode", "window_id"], dropna=False):
            if len(grp) >= 12:
                ax.plot(pd.to_datetime(grp["timestamp_utc"], utc=True).dt.hour, grp["prediction"], label="/".join(map(str, label))[:45], alpha=0.8)
        ax.set_xlabel("Hour UTC")
        ax.set_ylabel("Prediction")
        ax.set_title("Example Challenge-Like Windows")
        if ax.lines:
            ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_final_eval_vs_analogs(analog: pd.DataFrame, path: Path) -> None:
    _simple_bar_plot(analog, path, "zone", "within_envelope_share", "Final Forecast Within Historical Analog Envelope")


def _plot_over_under(primary_summary: pd.DataFrame, path: Path) -> None:
    data = _over_under_table(primary_summary)
    _simple_bar_plot(data, path, "zone", "overprediction_frequency", "Overprediction Frequency")


def _simple_bar_plot(data: pd.DataFrame, path: Path, x_col: str, y_col: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    if data.empty or x_col not in data.columns or y_col not in data.columns:
        ax.text(0.5, 0.5, f"No data: {title}", ha="center", va="center")
        ax.axis("off")
    else:
        work = data.copy()
        work["label"] = work[x_col].astype(str)
        if "model_name" in work.columns:
            work["label"] = work["label"] + "\n" + work["model_name"].astype(str)
        values = pd.to_numeric(work[y_col], errors="coerce").fillna(0.0)
        ax.bar(np.arange(len(work)), values)
        ax.set_xticks(np.arange(len(work)))
        ax.set_xticklabels(work["label"], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(y_col)
        ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _simple_line_plot(data: pd.DataFrame, path: Path, x_col: str, y_col: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    if data.empty or x_col not in data.columns or y_col not in data.columns:
        ax.text(0.5, 0.5, f"No data: {title}", ha="center", va="center")
        ax.axis("off")
    else:
        label_cols = [col for col in ["weather_mode", "zone", "model_family", "model_name"] if col in data.columns]
        for keys, grp in data.groupby(label_cols, dropna=False):
            label = "/".join(map(str, keys if isinstance(keys, tuple) else (keys,)))
            ax.plot(pd.to_numeric(grp[x_col], errors="coerce"), pd.to_numeric(grp[y_col], errors="coerce"), marker="o", linewidth=1, label=label[:60])
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title)
        if ax.lines:
            ax.legend(fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
