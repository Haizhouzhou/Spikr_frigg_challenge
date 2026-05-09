from __future__ import annotations

import pandas as pd


def convex_blend(left: pd.Series, right: pd.Series, weight_left: float) -> pd.Series:
    return weight_left * pd.to_numeric(left, errors="coerce") + (1.0 - weight_left) * pd.to_numeric(right, errors="coerce")


BLEND_WEIGHTS = [0.0, 0.25, 0.50, 0.75, 1.0]

