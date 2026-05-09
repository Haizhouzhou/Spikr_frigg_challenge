from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SCORING_Q


def scoring_loss(y_true, y_pred, q: float = SCORING_Q) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        return float("nan")
    residual = y[mask] - p[mask]
    return float(np.mean(np.where(residual >= 0, q * residual, (q - 1) * residual)))


def metric_row(y_true, y_pred, prefix: str | None = None, q: float = SCORING_Q) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        base = {
            "pinball_q045": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "overprediction_frequency": float("nan"),
            "underprediction_frequency": float("nan"),
        }
    else:
        err = p[mask] - y[mask]
        base = {
            "pinball_q045": scoring_loss(y[mask], p[mask], q=q),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "bias": float(np.mean(err)),
            "overprediction_frequency": float(np.mean(err > 0)),
            "underprediction_frequency": float(np.mean(err < 0)),
        }
    if prefix:
        return {f"{prefix}_{key}": value for key, value in base.items()}
    return base


def score_dataframe(df: pd.DataFrame, actual_col: str, pred_col: str, group_cols: list[str] | None = None) -> pd.DataFrame:
    if not group_cols:
        return pd.DataFrame([metric_row(df[actual_col], df[pred_col])])
    rows = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(metric_row(grp[actual_col], grp[pred_col]))
        row["row_count"] = len(grp)
        rows.append(row)
    return pd.DataFrame(rows)

