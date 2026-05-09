from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, METADATA_DIR
from src.io_utils import ensure_dirs, save_raw_snapshot, utc_now, write_json, write_parquet_or_csv

BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
SELECTED_DATASETS = ["nrg_cb_pem", "nrg_inf_epc", "nrg_inf_epcrw", "nrg_cb_em", "nrg_chdd_m", "nrg_pc_205"]


def _stamp(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def _jsonstat_records(payload: dict[str, Any], dataset: str, geo: str, fetched_at_utc: pd.Timestamp) -> pd.DataFrame:
    ids = payload.get("id") or []
    sizes = payload.get("size") or []
    values = payload.get("value") or {}
    if isinstance(values, list):
        values = {str(i): v for i, v in enumerate(values) if v is not None}
    dimensions = payload.get("dimension") or {}
    dim_code_by_pos: dict[str, list[str]] = {}
    dim_label_by_code: dict[str, dict[str, str]] = {}
    for dim_id, size in zip(ids, sizes, strict=False):
        dim = dimensions.get(dim_id, {})
        category = dim.get("category", {})
        index = category.get("index", {})
        if isinstance(index, dict):
            codes = [None] * size
            for code, pos in index.items():
                if int(pos) < size:
                    codes[int(pos)] = code
            dim_code_by_pos[dim_id] = [code if code is not None else str(i) for i, code in enumerate(codes)]
        else:
            dim_code_by_pos[dim_id] = list(map(str, index))
        labels = category.get("label", {})
        dim_label_by_code[dim_id] = {str(k): str(v) for k, v in labels.items()} if isinstance(labels, dict) else {}

    multipliers = []
    product = 1
    for size in reversed(sizes):
        multipliers.insert(0, product)
        product *= int(size)

    rows = []
    for flat_key, value in values.items():
        try:
            flat_idx = int(flat_key)
            coords = []
            remainder = flat_idx
            for size, multiplier in zip(sizes, multipliers, strict=False):
                coord = remainder // multiplier
                remainder = remainder % multiplier
                coords.append(coord)
        except Exception:
            continue
        row = {
            "dataset": dataset,
            "dataset_label": payload.get("label", ""),
            "geo_query": geo,
            "value": pd.to_numeric(value, errors="coerce"),
            "source": "eurostat",
            "available_at_utc": fetched_at_utc,
        }
        for dim_id, coord in zip(ids, coords, strict=False):
            codes = dim_code_by_pos.get(dim_id, [])
            code = codes[int(coord)] if int(coord) < len(codes) else str(coord)
            row[f"dim_{dim_id}"] = code
            row[f"label_{dim_id}"] = dim_label_by_code.get(dim_id, {}).get(code, code)
        rows.append(row)
    out = pd.DataFrame(rows)
    if "dim_time" in out.columns:
        out = out.rename(columns={"dim_time": "time_period"})
    if "dim_geo" in out.columns:
        out = out.rename(columns={"dim_geo": "country_code", "label_geo": "geography"})
    return out


def _write_reports(df: pd.DataFrame) -> None:
    audit_dir = DATA_RAW_AUDIT_DIR / "eurostat"
    audit_dir.mkdir(parents=True, exist_ok=True)
    schema_lines = ["# Schema report: Eurostat selected datasets", "", f"- rows: {len(df)}", f"- columns: {len(df.columns)}", "", "| column | dtype | non_null |", "|---|---:|---:|"]
    for col in df.columns:
        schema_lines.append(f"| {col} | {df[col].dtype} | {int(df[col].notna().sum())} |")
    (audit_dir / "schema_report.md").write_text("\n".join(schema_lines) + "\n", encoding="utf-8")
    if df.empty:
        coverage = pd.DataFrame(columns=["dataset", "country_code", "rows", "time_min", "time_max"])
    else:
        coverage = (
            df.groupby(["dataset", "country_code"], dropna=False)
            .agg(rows=("value", "count"), time_min=("time_period", "min"), time_max=("time_period", "max"))
            .reset_index()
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


def download_selected_eurostat(start_year: int = 2015, fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    ensure_dirs()
    fetched_at_utc = fetched_at_utc or utc_now()
    session = requests.Session()
    frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    for dataset in SELECTED_DATASETS:
        for geo in ("DE", "ES"):
            params = {"geo": geo, "sinceTimePeriod": str(start_year)}
            try:
                response = session.get(f"{BASE_URL}/{dataset}", params=params, timeout=60)
                attempt = {
                    "dataset": dataset,
                    "geo": geo,
                    "status_code": response.status_code,
                    "ok": response.status_code < 400,
                    "bytes": len(response.content),
                }
                if response.status_code < 400:
                    payload = response.json()
                    raw_path = save_raw_snapshot(payload, "eurostat", f"{dataset}_{geo}_since_{start_year}", fetched_at_utc)
                    parsed = _jsonstat_records(payload, dataset, geo, fetched_at_utc)
                    if not parsed.empty:
                        frames.append(parsed)
                    attempt["rows"] = int(len(parsed))
                    attempt["snapshot_path"] = str(raw_path)
                    manifest_rows.append(
                        {
                            "dataset": dataset,
                            "geo": geo,
                            "params": str(params),
                            "raw_snapshot_path": str(raw_path),
                            "rows": int(len(parsed)),
                            "fetched_at_utc": fetched_at_utc.isoformat(),
                        }
                    )
                else:
                    attempt["text"] = response.text[:500]
                attempts.append(attempt)
            except Exception as exc:
                attempts.append({"dataset": dataset, "geo": geo, "ok": False, "error": repr(exc)})
    out = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    data_path = write_parquet_or_csv(out, DATA_DIR / "long_term_eurostat.parquet")
    manifest_path = METADATA_DIR / "eurostat_source_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    _write_reports(out)
    access = {
        "source": "eurostat",
        "ok": not out.empty,
        "datasets": SELECTED_DATASETS,
        "rows": int(len(out)),
        "data_path": str(data_path),
        "manifest_path": str(manifest_path),
        "attempts": attempts,
        "fetched_at_utc": fetched_at_utc.isoformat(),
    }
    write_json(DATA_RAW_AUDIT_DIR / "eurostat" / "access_test.json", access)
    return access


def fetch_eurostat() -> dict[str, Any]:
    return download_selected_eurostat(start_year=2015)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Fetch selected Eurostat public long-term datasets.")
    parser.add_argument("--start-year", type=int, default=2015)
    args = parser.parse_args()
    print(download_selected_eurostat(start_year=args.start_year))


if __name__ == "__main__":
    _main()
