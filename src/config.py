from __future__ import annotations

from pathlib import Path

import pandas as pd

TEAM_NAME = "Spikr"
AS_OF_UTC = pd.Timestamp("2026-05-09T21:59:00Z")

EVAL_START_UTC = pd.Timestamp("2026-05-11T00:00:00Z")
EVAL_END_UTC = pd.Timestamp("2026-05-11T23:00:00Z")
LOCAL_TZ = "Europe/Berlin"
SCORING_Q = 0.45
SUBMISSION_TIMESTAMP_MODE = "statement_cest"
TIMESTAMP_MODES = ("statement_cest", "sample_offset_compat")
CENTRAL_QUANTILES = (0.40, 0.42, 0.43, 0.44, 0.45, 0.46, 0.48, 0.50)
TAIL_QUANTILES = (0.025, 0.975)
ALL_QUANTILES = tuple(sorted(set(CENTRAL_QUANTILES + TAIL_QUANTILES)))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data_raw"
DATA_RAW_AUDIT_DIR = PROJECT_ROOT / "data_raw_audit"
DATA_CLEANING_DIR = PROJECT_ROOT / "data_cleaning"
DATA_DIR = PROJECT_ROOT / "data"
METADATA_DIR = DATA_DIR / "metadata"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FINAL_OUTPUTS_DIR = OUTPUTS_DIR / "final"
FALLBACK_OUTPUTS_DIR = OUTPUTS_DIR / "fallback"

SOURCE_REGISTRY_PATH = PROJECT_ROOT / "source_registry.yaml"

ZONES = ("DE-LU", "ES")

DE_LU_POINTS = [
    ("Hamburg", 53.55, 9.99, 0.20),
    ("Bremerhaven", 53.54, 8.58, 0.10),
    ("Berlin", 52.52, 13.40, 0.20),
    ("Frankfurt", 50.11, 8.68, 0.15),
    ("Munich", 48.14, 11.58, 0.20),
    ("Stuttgart", 48.78, 9.18, 0.15),
]

ES_POINTS = [
    ("Madrid", 40.42, -3.70, 0.25),
    ("Seville", 37.39, -5.99, 0.20),
    ("Barcelona", 41.39, 2.16, 0.15),
    ("Zaragoza", 41.65, -0.89, 0.15),
    ("Valencia", 39.47, -0.38, 0.10),
    ("A Coruña", 43.37, -8.40, 0.15),
]

WEATHER_POINTS = {
    "DE-LU": DE_LU_POINTS,
    "ES": ES_POINTS,
}


def _validate_weights() -> None:
    for zone, points in WEATHER_POINTS.items():
        total = sum(float(point[3]) for point in points)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Weather weights for {zone} sum to {total}, expected 1.0")


_validate_weights()
