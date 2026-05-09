from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_smoke_feature_vocabulary_matches_if_present():
    report = Path("data/metadata/model_matrix_report_smoke.json")
    if not report.exists():
        return
    feature_cols = json.loads(report.read_text())["feature_columns"]
    de = pd.read_parquet("data/model_matrix_all_days_de_lu_smoke.parquet")
    es = pd.read_parquet("data/model_matrix_all_days_es_smoke.parquet")
    assert list(de[feature_cols].columns) == list(es[feature_cols].columns)

