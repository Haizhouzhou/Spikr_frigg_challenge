from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import ZONES


def plot_final_forecast(predictions: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    x = pd.to_datetime(predictions["timestamp"])
    for zone in ZONES:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, predictions[f"{zone} p50"], label="p50", color="black")
        ax.fill_between(x, predictions[f"{zone} p025"], predictions[f"{zone} p975"], alpha=0.20, label="p025-p975")
        ax.set_title(f"{zone} final 24-hour forecast")
        ax.set_ylabel("EUR/MWh")
        ax.tick_params(axis="x", rotation=35)
        ax.legend()
        fig.tight_layout()
        path = out_dir / f"final_forecast_{zone.lower().replace('-', '_')}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_leaderboard(df: pd.DataFrame, out_dir: Path, name: str) -> Path | None:
    if df.empty or "weighted_score" not in df.columns:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    work = df.copy().head(20)
    label_col = "baseline" if "baseline" in work.columns else "model_name" if "model_name" in work.columns else "candidate_name"
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(work[label_col].astype(str), work["weighted_score"])
    ax.invert_yaxis()
    ax.set_xlabel("Weighted pinball q=0.45")
    ax.set_title(name)
    fig.tight_layout()
    path = out_dir / f"{name.lower().replace(' ', '_')}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path

