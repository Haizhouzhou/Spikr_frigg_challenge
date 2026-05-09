from __future__ import annotations

import argparse
import re
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.config import DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR
from src.io_utils import write_parquet_or_csv

MADRID_TZ = ZoneInfo("Europe/Madrid")

FUEL_FEATURE_SCHEMA = [
    "date",
    "timestamp_utc",
    "regional_gas_proxy",
    "gas_proxy_7d_mean",
    "gas_proxy_30d_mean",
    "gas_proxy_change_1d",
    "gas_proxy_change_7d",
    "source",
    "available_at_utc",
    "raw_file",
]


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:5])
    counts = {sep: sample.count(sep) for sep in [",", ";", "\t"]}
    return max(counts, key=counts.get) if counts else ";"


def _detect_decimal(text: str, delimiter: str) -> str:
    sample = "\n".join(text.splitlines()[:100])
    comma_decimal = len(re.findall(r"\d+,\d+", sample))
    dot_decimal = len(re.findall(r"\d+\.\d+", sample))
    if delimiter == ";" and dot_decimal >= comma_decimal:
        return "."
    return "," if comma_decimal > dot_decimal else "."


def _read_manual_csv(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    delimiter = _detect_delimiter(text)
    decimal = _detect_decimal(text, delimiter)
    lines = text.splitlines()
    skiprows = 0
    for i, line in enumerate(lines[:10]):
        lower = line.lower()
        looks_like_header = any(token in lower for token in ("trading", "delivery", "product", "price", "index"))
        if line.count(delimiter) >= 2 and looks_like_header:
            skiprows = i
            break
    df = pd.read_csv(StringIO(text), sep=delimiter, decimal=decimal, skiprows=skiprows, engine="python")
    df = df.loc[:, [col for col in df.columns if not str(col).startswith("Unnamed") and str(col).strip() != ""]]
    df.columns = [str(col).strip().strip('"') for col in df.columns]
    return df, {"delimiter": delimiter, "decimal": decimal, "skiprows": str(skiprows)}


def _first_matching(columns: list[str], patterns: list[str]) -> str | None:
    scored: list[tuple[int, str]] = []
    for col in columns:
        lower = col.lower()
        for i, pattern in enumerate(patterns):
            if pattern in lower:
                scored.append((i, col))
                break
    if not scored:
        return None
    return sorted(scored)[0][1]


def _parse_date_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, dayfirst=True, errors="coerce").dt.date.astype("string")


def _availability_for_gas_day(date_value: str) -> pd.Timestamp:
    day = pd.Timestamp(date_value)
    return (pd.Timestamp(day.date(), tz=MADRID_TZ) + pd.Timedelta(days=1, hours=21, minutes=30)).tz_convert("UTC")


def _manual_file_to_features(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    raw, read_meta = _read_manual_csv(path)
    raw_preview = raw.head(200).copy()
    raw_preview["raw_file"] = str(path)
    columns = list(raw.columns)
    date_col = _first_matching(columns, ["first day delivery", "gas day", "delivery date", "date", "fecha"])
    trading_col = _first_matching(columns, ["trading day", "fecha"])
    product_col = _first_matching(columns, ["product"])
    place_col = _first_matching(columns, ["place of delivery", "delivery point", "hub", "pvb"])
    price_col = _first_matching(columns, ["pvb", "€/mwh", "eur/mwh", "price index", "daily price", "price", "index"])
    if price_col is None:
        numeric_cols = [col for col in columns if pd.to_numeric(raw[col], errors="coerce").notna().sum() > 0]
        price_col = numeric_cols[-1] if numeric_cols else None
    if date_col is None or price_col is None:
        raise ValueError(f"Could not infer date/price columns for {path.name}")

    work = raw.copy()
    if place_col:
        place = work[place_col].astype(str)
        pvb = work.loc[place.str.contains("PVB", case=False, na=False)]
        if not pvb.empty:
            work = pvb.copy()
    if product_col:
        product = work[product_col].astype(str)
        daily = work.loc[product.str.contains("D\\+1|GDAES", case=False, regex=True, na=False)]
        if not daily.empty:
            work = daily.copy()
    parsed = pd.DataFrame(
        {
            "date": _parse_date_series(work[date_col]),
            "regional_gas_proxy": pd.to_numeric(work[price_col], errors="coerce"),
            "raw_file": str(path),
        }
    )
    if trading_col:
        parsed["trading_day"] = _parse_date_series(work[trading_col])
    parsed = parsed.dropna(subset=["date", "regional_gas_proxy"])
    parsed = parsed.sort_values(["date", "raw_file"]).drop_duplicates(["date"], keep="last")
    parsed["timestamp_utc"] = pd.to_datetime(parsed["date"], utc=True, errors="coerce")
    parsed["available_at_utc"] = parsed["date"].map(_availability_for_gas_day)
    parsed["source"] = "mibgas_manual"
    return parsed, raw_preview, read_meta | {"date_col": date_col, "price_col": price_col, "place_col": place_col or "", "product_col": product_col or ""}


def _write_reports(df: pd.DataFrame, previews: list[pd.DataFrame], parse_meta: list[dict[str, str]]) -> None:
    audit_dir = DATA_RAW_AUDIT_DIR / "mibgas"
    audit_dir.mkdir(parents=True, exist_ok=True)
    schema_path = audit_dir / "schema_report.md"
    lines = ["# Schema report: MIBGAS manual gas proxy", "", f"- rows: {len(df)}", f"- columns: {len(df.columns)}", "", "## Parsed Schema", "", "| column | dtype | non_null |", "|---|---:|---:|"]
    for col in df.columns:
        lines.append(f"| {col} | {df[col].dtype} | {int(df[col].notna().sum())} |")
    lines.extend(["", "## Parser Metadata", ""])
    for meta in parse_meta:
        lines.append(f"- {meta}")
    schema_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if df.empty:
        coverage = pd.DataFrame(columns=["source", "rows", "date_min", "date_max", "available_at_min_utc", "available_at_max_utc"])
    else:
        coverage = pd.DataFrame(
            [
                {
                    "source": "mibgas_manual",
                    "rows": len(df),
                    "date_min": df["date"].min(),
                    "date_max": df["date"].max(),
                    "available_at_min_utc": pd.to_datetime(df["available_at_utc"], utc=True).min().isoformat(),
                    "available_at_max_utc": pd.to_datetime(df["available_at_utc"], utc=True).max().isoformat(),
                }
            ]
        )
    coverage.to_csv(audit_dir / "coverage_report.csv", index=False)
    missing = pd.DataFrame(
        {
            "column": list(df.columns),
            "missing_count": [int(df[col].isna().sum()) for col in df.columns],
            "missing_fraction": [float(df[col].isna().mean()) if len(df) else 0.0 for col in df.columns],
        }
    )
    missing.to_csv(audit_dir / "missingness_report.csv", index=False)
    if previews:
        pd.concat(previews, ignore_index=True, sort=False).to_csv(audit_dir / "manual_raw_preview.csv", index=False)


def clean_fuel() -> Path:
    manual_dir = DATA_RAW_DIR / "mibgas" / "manual"
    frames: list[pd.DataFrame] = []
    previews: list[pd.DataFrame] = []
    meta_rows: list[dict[str, str]] = []
    errors: list[str] = []
    for path in sorted(manual_dir.glob("*.csv")):
        try:
            parsed, preview, meta = _manual_file_to_features(path)
            frames.append(parsed)
            previews.append(preview)
            meta_rows.append({"raw_file": str(path), **meta})
        except Exception as exc:
            errors.append(f"{path}: {exc!r}")

    if frames:
        fuel = pd.concat(frames, ignore_index=True)
        fuel = fuel.sort_values(["date", "available_at_utc"]).drop_duplicates(["date"], keep="last")
        fuel["regional_gas_proxy"] = pd.to_numeric(fuel["regional_gas_proxy"], errors="coerce")
        fuel = fuel.sort_values("date")
        fuel["gas_proxy_7d_mean"] = fuel["regional_gas_proxy"].rolling(7, min_periods=1).mean()
        fuel["gas_proxy_30d_mean"] = fuel["regional_gas_proxy"].rolling(30, min_periods=1).mean()
        fuel["gas_proxy_change_1d"] = fuel["regional_gas_proxy"].diff(1)
        fuel["gas_proxy_change_7d"] = fuel["regional_gas_proxy"].diff(7)
        for col in FUEL_FEATURE_SCHEMA:
            if col not in fuel.columns:
                fuel[col] = pd.NA
        fuel = fuel[FUEL_FEATURE_SCHEMA]
        out_path = write_parquet_or_csv(fuel, DATA_DIR / "fuel_features.parquet")
        write_parquet_or_csv(fuel, DATA_DIR / "fuel.parquet")
    else:
        fuel = pd.DataFrame(columns=FUEL_FEATURE_SCHEMA)
        out_path = write_parquet_or_csv(fuel, DATA_DIR / "fuel_features.parquet")
        write_parquet_or_csv(fuel, DATA_DIR / "fuel.parquet")
        fail_path = DATA_RAW_AUDIT_DIR / "mibgas" / "manual_parse_failed.md"
        fail_path.parent.mkdir(parents=True, exist_ok=True)
        fail_path.write_text("# MIBGAS manual parse failed\n\n" + "\n".join(f"- {err}" for err in errors), encoding="utf-8")
    if errors and frames:
        warn_path = DATA_RAW_AUDIT_DIR / "mibgas" / "manual_parse_warnings.md"
        warn_path.parent.mkdir(parents=True, exist_ok=True)
        warn_path.write_text("# MIBGAS manual parse warnings\n\n" + "\n".join(f"- {err}" for err in errors), encoding="utf-8")
    _write_reports(fuel, previews, meta_rows)
    return out_path


def _main() -> None:
    argparse.ArgumentParser(description="Clean MIBGAS manual gas proxy snapshots.").parse_args()
    print(clean_fuel())


if __name__ == "__main__":
    _main()
