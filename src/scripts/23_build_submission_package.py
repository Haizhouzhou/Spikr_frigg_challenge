from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, FINAL_OUTPUTS_DIR, NOTEBOOKS_DIR, PROJECT_ROOT, TEAM_NAME
from src.validation.checks import assert_no_electricity_maps_paths
from src.validation.submission import validate_submission


def _allowed_data_files() -> list[Path]:
    patterns = [
        "README_DATA.md",
        "prices.parquet",
        "weather.parquet",
        "fuel_features.parquet",
        "feature_store_de_lu.parquet",
        "feature_store_es.parquet",
        "model_matrix_all_days_de_lu.parquet",
        "model_matrix_all_days_es.parquet",
        "model_matrix_mondays_de_lu.parquet",
        "model_matrix_mondays_es.parquet",
        "eval_features_de_lu.parquet",
        "eval_features_es.parquet",
        "long_term_ember.parquet",
        "long_term_eurostat.parquet",
        "long_term_scenario_inputs.parquet",
        "long_term_demo_forecast.parquet",
        "final_prediction_snapshot.csv",
    ]
    files = [DATA_DIR / name for name in patterns if (DATA_DIR / name).exists()]
    files.extend(sorted((DATA_DIR / "metadata").glob("*.csv")))
    files.extend(sorted((DATA_DIR / "metadata").glob("*.json")))
    return [path for path in files if "_smoke" not in path.name]


def _safe_arcname(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def _validate_zip_no_private(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    bad = [name for name in names if ".env" in name or "data_raw/" in name or "electricity_maps" in name.lower()]
    if bad:
        raise ValueError(f"Private or excluded files in zip: {bad[:10]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final Spikr submission package.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    suffix = "_smoke" if args.smoke else ""
    FINAL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    prediction_path = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions{suffix}.csv"
    if not prediction_path.exists() and args.smoke:
        prediction_path = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_predictions_smoke.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(prediction_path)
    validate_submission(pd.read_csv(prediction_path), "statement_cest")
    if not args.smoke:
        (DATA_DIR / "final_prediction_snapshot.csv").write_text(prediction_path.read_text(encoding="utf-8"), encoding="utf-8")

    notebook_path = NOTEBOOKS_DIR / f"{TEAM_NAME}_model.ipynb"
    if not notebook_path.exists():
        raise FileNotFoundError(notebook_path)

    data_zip = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_data{suffix}.zip"
    files = _allowed_data_files()
    assert_no_electricity_maps_paths(files)
    with zipfile.ZipFile(data_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, _safe_arcname(path))
    _validate_zip_no_private(data_zip)

    submission_zip = FINAL_OUTPUTS_DIR / f"{TEAM_NAME}_submission{suffix}.zip"
    with zipfile.ZipFile(submission_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(prediction_path, f"{TEAM_NAME}_predictions.csv")
        zf.write(notebook_path, f"{TEAM_NAME}_model.ipynb")
        zf.write(data_zip, f"{TEAM_NAME}_data.zip")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(submission_zip) as zf:
            names = sorted(zf.namelist())
            if names != [f"{TEAM_NAME}_data.zip", f"{TEAM_NAME}_model.ipynb", f"{TEAM_NAME}_predictions.csv"]:
                raise ValueError(f"Unexpected top-level submission contents: {names}")
            zf.extractall(tmp_path)
        validate_submission(pd.read_csv(tmp_path / f"{TEAM_NAME}_predictions.csv"), "statement_cest")
        with zipfile.ZipFile(tmp_path / f"{TEAM_NAME}_data.zip") as data_zf:
            data_names = data_zf.namelist()
            if not any(name.endswith("README_DATA.md") for name in data_names):
                raise ValueError("Data zip must include README_DATA.md")
            if any("electricity_maps" in name.lower() or ".env" in name for name in data_names):
                raise ValueError("Data zip contains private/excluded files")
    report = {
        "smoke": args.smoke,
        "prediction": str(prediction_path),
        "notebook": str(notebook_path),
        "data_zip": str(data_zip),
        "submission_zip": str(submission_zip),
        "data_file_count": len(files),
    }
    (FINAL_OUTPUTS_DIR / f"package_validation_report{suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
