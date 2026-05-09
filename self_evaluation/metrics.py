from __future__ import annotations

import numpy as np
import pandas as pd

from self_evaluation.config import SCORING_Q


def scoring_loss(y_true, y_pred, q: float = SCORING_Q) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        return float("nan")
    residual = y[mask] - p[mask]
    return float(np.mean(np.where(residual >= 0, q * residual, (q - 1.0) * residual)))


def metric_row(y_true, y_pred, q: float = SCORING_Q) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        return {
            "pinball_q045": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "overprediction_frequency": float("nan"),
            "underprediction_frequency": float("nan"),
            "row_count": 0,
        }
    err = p[mask] - y[mask]
    return {
        "pinball_q045": scoring_loss(y[mask], p[mask], q=q),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "overprediction_frequency": float(np.mean(err > 0)),
        "underprediction_frequency": float(np.mean(err < 0)),
        "row_count": int(mask.sum()),
    }


def interval_row(y_true, p025, p50, p975) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(p025, dtype=float)
    mid = np.asarray(p50, dtype=float)
    hi = np.asarray(p975, dtype=float)
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(mid) & np.isfinite(hi)
    if not mask.any():
        return {
            "interval_coverage": float("nan"),
            "interval_width_mean": float("nan"),
            "interval_inversion_frequency": float("nan"),
            "p50_below_p025_frequency": float("nan"),
            "p50_above_p975_frequency": float("nan"),
        }
    return {
        "interval_coverage": float(np.mean((lo[mask] <= y[mask]) & (y[mask] <= hi[mask]))),
        "interval_width_mean": float(np.mean(hi[mask] - lo[mask])),
        "interval_inversion_frequency": float(np.mean(lo[mask] > hi[mask])),
        "p50_below_p025_frequency": float(np.mean(mid[mask] < lo[mask])),
        "p50_above_p975_frequency": float(np.mean(mid[mask] > hi[mask])),
    }


def score_predictions(df: pd.DataFrame, actual_col: str = "actual", pred_col: str = "prediction") -> dict[str, float]:
    return metric_row(df[actual_col], df[pred_col])


def shape_metrics_24h(df: pd.DataFrame, value_col: str, timestamp_col: str = "timestamp_utc") -> dict[str, float]:
    work = df[[timestamp_col, value_col]].copy()
    work[timestamp_col] = pd.to_datetime(work[timestamp_col], utc=True, errors="coerce")
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[timestamp_col, value_col]).sort_values(timestamp_col)
    if work.empty:
        return {
            "row_count": 0,
            "min_value": float("nan"),
            "max_value": float("nan"),
            "peak_to_trough": float("nan"),
            "std": float("nan"),
            "morning_ramp": float("nan"),
            "evening_ramp": float("nan"),
            "first_last_delta": float("nan"),
        }
    hours = work[timestamp_col].dt.hour
    values = work[value_col]
    night = values[hours.isin([0, 1, 2, 3])]
    morning = values[hours.isin([6, 7, 8, 9])]
    midday = values[hours.isin([12, 13, 14, 15])]
    evening = values[hours.isin([17, 18, 19, 20])]
    return {
        "row_count": int(len(work)),
        "min_value": float(values.min()),
        "max_value": float(values.max()),
        "min_hour_utc": int(hours.iloc[int(np.argmin(values.to_numpy()))]),
        "max_hour_utc": int(hours.iloc[int(np.argmax(values.to_numpy()))]),
        "peak_to_trough": float(values.max() - values.min()),
        "std": float(values.std(ddof=0)),
        "morning_ramp": float(morning.mean() - night.mean()) if len(morning) and len(night) else float("nan"),
        "evening_ramp": float(evening.mean() - midday.mean()) if len(evening) and len(midday) else float("nan"),
        "first_last_delta": float(values.iloc[-1] - values.iloc[0]),
    }
