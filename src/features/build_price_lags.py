from __future__ import annotations

import pandas as pd

from src.features.build_sunday_features import build_sunday_features


def build_price_lag_features(price_history: pd.DataFrame, zone: str, grid: pd.DataFrame) -> pd.DataFrame:
    return build_sunday_features(price_history, zone, grid)

