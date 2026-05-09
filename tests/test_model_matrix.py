from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


def test_smoke_eval_matrices_have_24_rows_if_present():
    for path in [Path("data/eval_features_de_lu_smoke.parquet"), Path("data/eval_features_es_smoke.parquet")]:
        if path.exists():
            df = pd.read_parquet(path)
            assert len(df) == 24
            report = json.loads(Path("data/metadata/model_matrix_report_smoke.json").read_text())
            feature_cols = report["feature_columns"]
            assert not df[feature_cols].isna().any().any()
