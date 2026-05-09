from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "self_evaluation"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_FINAL_DIR = PROJECT_ROOT / "outputs" / "final"

DATASETS_DIR = PACKAGE_ROOT / "datasets"
FOLDS_DIR = DATASETS_DIR / "folds"
WINDOWS_DIR = DATASETS_DIR / "windows"
OUTPUTS_DIR = PACKAGE_ROOT / "outputs"
GLOBAL_REPORTS_DIR = OUTPUTS_DIR / "reports"
GLOBAL_TABLES_DIR = OUTPUTS_DIR / "tables"
GLOBAL_FIGURES_DIR = OUTPUTS_DIR / "figures"
GLOBAL_MODEL_SHEET_DIR = OUTPUTS_DIR / "model_sheet"
LOGS_DIR = PACKAGE_ROOT / "logs"
SLURM_LOGS_DIR = LOGS_DIR / "slurm"
MODEL_SHEET_DIR = PACKAGE_ROOT / "model_sheet"

ZONES = ("DE-LU", "ES")
ZONE_KEYS = {"DE-LU": "de_lu", "ES": "es"}
WEATHER_MODES = ("strict_no_weather", "weather_archive_assumption")
SCORING_Q = 0.45

OFFICIAL_TARGET_START_UTC = pd.Timestamp("2026-05-11T00:00:00Z")
OFFICIAL_TARGET_END_UTC = pd.Timestamp("2026-05-11T23:00:00Z")


@dataclass(frozen=True)
class SelectedConfig:
    zone: str
    model_family: str
    feature_set: str
    quantile: float
    model_name: str


SELECTED_CONFIGS = {
    "DE-LU": SelectedConfig(
        zone="DE-LU",
        model_family="lgbm_delta",
        feature_set="F5",
        quantile=0.48,
        model_name="de_lu_F5_q0_48_delta",
    ),
    "ES": SelectedConfig(
        zone="ES",
        model_family="lgbm_delta",
        feature_set="F3",
        quantile=0.42,
        model_name="es_F3_q0_42_delta",
    ),
}

LABEL_COLUMNS = {
    "price_eur_mwh",
    "target_delta",
    "label_available_at_utc",
}

NON_FEATURE_COLUMNS = {
    "timestamp_utc",
    "timestamp_local",
    "local_date",
    "target_day_utc",
    "target_start_utc",
    "simulated_as_of_utc",
    "source_simulated_as_of_utc",
    "fold_simulated_as_of_utc",
    "zone",
    "weather_availability_mode",
    "fold_id",
    "window_id",
    "window_set",
    "diagnostic",
    *LABEL_COLUMNS,
}

WEATHER_EXACT_COLUMNS = {
    "weather_available_at_utc",
    "weather_archive_assumption",
    "forecast_model",
}

WEATHER_DERIVED_COLUMNS = {
    "wind_speed_100m_cubed_capped",
    "solar_proxy",
    "wind_proxy",
    "cooling_degree_proxy",
    "heating_degree_proxy",
    "load_proxy",
    "renewable_share_proxy",
    "residual_load_proxy",
    "solar_ramp_proxy",
    "wind_ramp_proxy",
    "residual_load_ramp",
    "is_low_residual_load_regime",
    "is_high_residual_load_regime",
    "is_high_wind_regime",
    "is_high_solar_regime",
    "is_solar_cannibalization_hour",
    "is_evening_scarcity_hour",
    "is_negative_price_risk_regime",
    "solar_noon_x_shortwave",
    "evening_ramp_x_residual_load",
    "morning_ramp_x_residual_load",
    "wind_x_low_residual_load",
    "solar_x_workday",
    "gas_x_residual_load",
    "temperature_x_workday",
    "recent_volatility_x_residual_load",
}

WEATHER_COLUMN_PREFIXES = (
    "temperature_",
    "wind_speed_",
    "shortwave_",
    "cloud_",
    "precipitation",
)

WINDOW_SETS = (
    "recent_spring_mondays",
    "recent_mondays",
    "all_spring_mondays",
    "rolling_all_days",
    "last_30_days",
    "closest_weather_analogs_to_official_eval",
    "closest_previous_curve_analogs_to_official_eval",
    "de_lu_negative_price_risk_windows",
    "es_solar_midday_stress_windows",
    "es_evening_ramp_stress_windows",
    "stress_low_price_actual_diagnostic",
    "stress_high_price_actual_diagnostic",
    "stress_high_volatility_actual_diagnostic",
)

FINAL_RECOMMENDATIONS = (
    "KEEP_FINAL_LGBM_MODELS",
    "SWITCH_DE_LU_TO_BASELINE",
    "SWITCH_ES_TO_BASELINE",
    "SWITCH_BOTH_TO_BASELINE",
    "USE_ZONE_SPECIFIC_BLEND",
    "KEEP_PACKAGE_BUT_IMPROVE_INTERVALS",
    "REQUIRE_FINAL_REFRESH_BEFORE_DECISION",
)


def normalise_run_id(run_id: str | None = None, smoke: bool = False) -> str:
    if run_id:
        return run_id
    if os.environ.get("RUN_ID"):
        return os.environ["RUN_ID"]
    return "smoke" if smoke else pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%SZ")


def weather_modes_from_arg(value: str) -> tuple[str, ...]:
    if value == "both":
        return WEATHER_MODES
    if value not in WEATHER_MODES:
        raise ValueError(f"Unknown weather mode {value!r}; expected one of {WEATHER_MODES} or 'both'")
    return (value,)


def ensure_base_dirs() -> None:
    for path in [
        DATASETS_DIR,
        FOLDS_DIR,
        WINDOWS_DIR,
        OUTPUTS_DIR,
        GLOBAL_REPORTS_DIR,
        GLOBAL_TABLES_DIR,
        GLOBAL_FIGURES_DIR,
        GLOBAL_MODEL_SHEET_DIR,
        LOGS_DIR,
        SLURM_LOGS_DIR,
        MODEL_SHEET_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def run_outputs_dir(run_id: str) -> Path:
    return OUTPUTS_DIR / run_id


def run_windows_dir(run_id: str) -> Path:
    return WINDOWS_DIR / run_id


def run_folds_dir(run_id: str) -> Path:
    return FOLDS_DIR / run_id
