from __future__ import annotations

import argparse

import pandas as pd
import yaml

from src.config import DATA_RAW_AUDIT_DIR, SOURCE_REGISTRY_PATH


def build_source_decision_matrix() -> pd.DataFrame:
    with SOURCE_REGISTRY_PATH.open("r", encoding="utf-8") as f:
        registry = yaml.safe_load(f) or {}
    rows = []
    for source_id, entry in registry.items():
        rows.append(
            {
                "source_id": source_id,
                "source_name": entry.get("source_name"),
                "type": entry.get("type"),
                "auth_env": entry.get("auth_env"),
                "planned_use": entry.get("planned_use"),
                "final_model_allowed": entry.get("final_model_allowed"),
                "license_risk": entry.get("license_risk"),
                "priority": entry.get("priority"),
                "notes": entry.get("notes"),
            }
        )
    matrix = pd.DataFrame(rows)
    out_path = DATA_RAW_AUDIT_DIR / "source_decision_matrix.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out_path, index=False)
    return matrix


def _main() -> None:
    argparse.ArgumentParser(description="Build source decision matrix from source_registry.yaml.").parse_args()
    matrix = build_source_decision_matrix()
    print(matrix.to_string(index=False))


if __name__ == "__main__":
    _main()

