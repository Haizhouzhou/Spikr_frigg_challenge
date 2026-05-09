from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATA_DIR, OUTPUTS_DIR, ZONES
from src.io.data_loaders import load_prices
from src.models.long_term import build_long_term_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Build isolated long-term forecast demo.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    suffix = "_smoke" if args.smoke else ""
    prices = load_prices()
    demo = build_long_term_demo(prices)
    if args.smoke:
        demo = demo.groupby("zone", group_keys=False).head(24 * 14).copy()
    out_path = DATA_DIR / f"long_term_demo_forecast{suffix}.parquet"
    demo.to_parquet(out_path, index=False)
    plot_dir = OUTPUTS_DIR / "reports" / "validation_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for zone in ZONES:
        z = demo.loc[demo["zone"].eq(zone)].iloc[:: max(1, len(demo.loc[demo["zone"].eq(zone)]) // 200)]
        fig, ax = plt.subplots(figsize=(10, 4))
        x = pd.to_datetime(z["timestamp_utc"], utc=True)
        ax.plot(x, z["p50"], color="black", linewidth=1)
        ax.fill_between(x, z["p025"], z["p975"], alpha=0.2)
        ax.set_title(f"{zone} long-term demo")
        ax.set_ylabel("EUR/MWh")
        fig.tight_layout()
        fig.savefig(plot_dir / f"long_term_demo_{zone.lower().replace('-', '_')}{suffix}.png", dpi=140)
        plt.close(fig)
    report = OUTPUTS_DIR / "reports" / f"long_term_demo{suffix}.md"
    report.write_text(
        "# Long-Term Demo\n\n"
        f"- Rows: {len(demo)}\n"
        "- This structural seasonal demo is isolated from the official 24-hour forecast.\n"
        "- Intervals widen with horizon and are intended for methodology demonstration only.\n",
        encoding="utf-8",
    )
    print(out_path)


if __name__ == "__main__":
    main()

