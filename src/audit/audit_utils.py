from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return path


def read_table_best_effort(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix == ".json":
        obj = pd.read_json(path)
        if isinstance(obj, pd.Series):
            return obj.to_frame().T
        return obj
    raise ValueError(f"Unsupported audit file type: {path}")


def find_time_columns(df: pd.DataFrame) -> list[str]:
    candidates = []
    for col in df.columns:
        lower = str(col).lower()
        if any(word in lower for word in ("timestamp", "datetime", "date", "time")):
            candidates.append(col)
    return candidates

