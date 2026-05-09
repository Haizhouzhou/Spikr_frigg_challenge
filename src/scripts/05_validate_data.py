from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, METADATA_DIR, OUTPUTS_DIR, SOURCE_REGISTRY_PATH
from src.io_utils import assert_available, ensure_dirs, write_json
from src.validate_submission import validate_submission


def _read_optional(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    csv_fallback = path.with_suffix(path.suffix + ".csv")
    if csv_fallback.exists():
        return pd.read_csv(csv_fallback)
    return pd.DataFrame()


def main() -> None:
    ensure_dirs()
    checks = []
    for name in [
        "prices",
        "weather",
        "fuel_features",
        "long_term_ember",
        "long_term_eurostat",
        "long_term_scenario_inputs",
        "feature_store_de_lu",
        "feature_store_es",
    ]:
        df = _read_optional(DATA_DIR / f"{name}.parquet")
        if not df.empty:
            assert_available(df, AS_OF_UTC, name)
            checks.append({"name": name, "rows": len(df), "availability_ok": True})
        else:
            checks.append({"name": name, "rows": 0, "availability_ok": True, "note": "empty optional table"})

    fallback_path = OUTPUTS_DIR / "fallback" / "Spikr_predictions.csv"
    if fallback_path.exists():
        validate_submission(pd.read_csv(fallback_path))
        checks.append({"name": "fallback_submission", "path": str(fallback_path), "ok": True})
    else:
        checks.append({"name": "fallback_submission", "ok": False, "note": "not yet built"})

    checks.append({"name": "source_registry", "path": str(SOURCE_REGISTRY_PATH), "exists": SOURCE_REGISTRY_PATH.exists()})
    report = {"as_of_utc": AS_OF_UTC.isoformat(), "checks": checks}
    out_path = write_json(METADATA_DIR / "validation_report.json", report)
    print(out_path)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Validate leakage-sensitive data and manifests.").parse_args()
    main()
