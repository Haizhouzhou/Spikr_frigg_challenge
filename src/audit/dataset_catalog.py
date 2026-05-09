from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import AS_OF_UTC, DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, EVAL_END_UTC, EVAL_START_UTC, METADATA_DIR, PROJECT_ROOT
from src.io_utils import ensure_dirs, write_json

CATALOG_DIR = DATA_RAW_AUDIT_DIR / "dataset_catalog"
PROFILE_DIR = CATALOG_DIR / "profiles"

CATALOG_COLUMNS = [
    "dataset_id",
    "source",
    "layer",
    "file_path",
    "file_type",
    "file_size_mb",
    "row_count_estimate",
    "column_count",
    "columns",
    "timestamp_columns",
    "availability_columns",
    "zone_columns",
    "value_columns",
    "date_range_min",
    "date_range_max",
    "zones_detected",
    "resolution_detected",
    "units_detected",
    "source_decision",
    "final_model_allowed",
    "use_for_eval_model",
    "use_for_long_term",
    "leakage_risk",
    "license_risk",
    "parsing_status",
    "quality_status",
    "notes",
]

COLUMN_DICTIONARY_COLUMNS = [
    "dataset_id",
    "file_path",
    "column_name",
    "inferred_type",
    "pandas_dtype_or_physical_type",
    "nullable",
    "missing_count",
    "missing_pct",
    "unique_count_estimate",
    "min_value",
    "max_value",
    "mean_value_if_numeric",
    "std_value_if_numeric",
    "sample_values",
    "inferred_unit",
    "inferred_semantic_role",
    "feature_candidate",
    "target_candidate",
    "join_key_candidate",
    "timestamp_candidate",
    "availability_candidate",
    "leakage_risk",
    "suggested_transformation",
    "notes",
]

USABILITY_COLUMNS = [
    "dataset_id",
    "source",
    "file_path",
    "usable_for_eval_training",
    "usable_for_eval_inference",
    "usable_for_validation",
    "usable_for_long_term",
    "usable_for_notebook_eda",
    "usable_for_cross_check",
    "usable_for_private_benchmark_only",
    "reason",
    "blockers",
    "required_cleaning",
    "leakage_constraints",
    "availability_logic",
    "recommended_action",
    "priority",
]

FEATURE_COLUMNS = [
    "feature_name",
    "source_dataset",
    "source_columns",
    "feature_family",
    "zones_supported",
    "short_term_usefulness",
    "long_term_usefulness",
    "expected_direction_de_lu",
    "expected_direction_es",
    "leakage_risk",
    "availability_requirement",
    "transformation_formula",
    "implementation_difficulty",
    "priority",
    "include_in_mvp",
    "include_in_stretch",
    "notes",
]

CORE_FILES = [
    DATA_DIR / "prices.parquet",
    DATA_DIR / "weather.parquet",
    DATA_DIR / "fuel_features.parquet",
    DATA_DIR / "long_term_ember.parquet",
    DATA_DIR / "long_term_eurostat.parquet",
    DATA_DIR / "long_term_scenario_inputs.parquet",
    DATA_DIR / "feature_store_de_lu.parquet",
    DATA_DIR / "feature_store_es.parquet",
]

CATALOG_OUTPUTS = {
    METADATA_DIR / "dataset_catalog.csv",
    METADATA_DIR / "dataset_catalog.json",
    METADATA_DIR / "dataset_catalog.md",
    METADATA_DIR / "column_dictionary.csv",
    METADATA_DIR / "column_dictionary.md",
    METADATA_DIR / "dataset_usability_matrix.csv",
    METADATA_DIR / "dataset_usability_matrix.md",
    METADATA_DIR / "feature_opportunities.csv",
    METADATA_DIR / "feature_opportunities.md",
    METADATA_DIR / "dataset_catalog_summary.json",
    METADATA_DIR / "dataset_catalog_validation_report.json",
    DATA_DIR / "README_DATA.md",
    CATALOG_DIR / "dataset_catalog_report.md",
    CATALOG_DIR / "file_inventory.csv",
    CATALOG_DIR / "column_dictionary_report.md",
    CATALOG_DIR / "usability_report.md",
    CATALOG_DIR / "feature_opportunity_report.md",
    CATALOG_DIR / "hidden_value_report.md",
    CATALOG_DIR / "hidden_value_candidates.csv",
    CATALOG_DIR / "catalog_issues.md",
}


@dataclass
class FileProfile:
    catalog_row: dict[str, Any]
    column_rows: list[dict[str, Any]]
    sample: pd.DataFrame | None


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def _dataset_id(path: Path) -> str:
    rel = _rel(path)
    stem = re.sub(r"[^A-Za-z0-9]+", "_", rel).strip("_").lower()
    return stem[:180]


def _file_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix:
        return suffix.lstrip(".")
    return "directory_member" if not path.is_file() else "unknown"


def _safe_float(value: Any) -> float | str:
    try:
        if pd.isna(value):
            return ""
        return float(value)
    except Exception:
        return ""


def _as_text_list(values: list[Any] | tuple[Any, ...] | set[Any], limit: int = 60) -> str:
    clean = [str(v) for v in values if str(v) and str(v) != "nan"]
    return "|".join(clean[:limit])


def _read_decisions() -> dict[str, dict[str, Any]]:
    path = DATA_RAW_AUDIT_DIR / "source_decision_matrix.csv"
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {}
    return {str(row["source"]): row.to_dict() for _, row in df.iterrows() if "source" in row}


def infer_source(path: Path) -> str:
    rel = _rel(path)
    parts = Path(rel).parts
    if len(parts) >= 2 and parts[0] == "data_raw":
        return parts[1]
    if len(parts) >= 2 and parts[0] == "data_raw_audit":
        if parts[1] == "source_cards" and path.suffix.lower() in {".yaml", ".yml"}:
            return path.stem
        return parts[1]
    name = path.name.lower()
    if name.startswith("feature_store_de_lu"):
        return "feature_store_de_lu"
    if name.startswith("feature_store_es"):
        return "feature_store_es"
    if name.startswith("prices"):
        return "entsoe"
    if name.startswith("weather"):
        return "open_meteo"
    if name.startswith("fuel"):
        return "mibgas"
    if "ember" in name:
        return "ember"
    if "eurostat" in name:
        return "eurostat"
    if "eraa" in name:
        return "eraa_2025"
    if "source_manifest" in name or "validation_report" in name or "catalog" in name:
        return "metadata"
    return "spikr"


def infer_layer(path: Path) -> str:
    rel = _rel(path)
    parts = Path(rel).parts
    lower = rel.lower()
    if parts and parts[0] == "data_raw_audit":
        return "raw_audit"
    if parts and parts[0] == "data_raw":
        if len(parts) > 1 and parts[1] == "electricity_maps":
            return "private_benchmark"
        if len(parts) > 1 and parts[1] == "manual_downloads":
            return "manual"
        if len(parts) > 1 and parts[1] == "eraa_2025":
            return "long_term"
        return "raw"
    if parts and parts[0] == "data":
        if len(parts) > 1 and parts[1] == "metadata":
            return "metadata"
        if "long_term" in lower:
            return "long_term"
        return "clean"
    return "metadata"


def _source_defaults(source: str, decisions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    decision = decisions.get(source, {})
    source_decision = str(decision.get("decision", ""))
    final_allowed = decision.get("final_model_allowed", True)
    if source == "electricity_maps":
        final_allowed = False
        source_decision = source_decision or "PRIVATE_BENCHMARK_ONLY"
    return {
        "source_decision": source_decision,
        "final_model_allowed": bool(final_allowed) if not pd.isna(final_allowed) else source != "electricity_maps",
        "use_for_eval_model": bool(decision.get("use_for_eval_model", False)) if decision else False,
        "use_for_long_term": bool(decision.get("use_for_long_term", False)) if decision else False,
        "leakage_risk": str(decision.get("leakage_risk", "medium") if decision else "medium"),
        "license_risk": str(decision.get("license_risk", "medium") if decision else ("high" if source == "electricity_maps" else "medium")),
    }


def _delimiter_from_sample(text: str) -> str:
    sample = "\n".join(text.splitlines()[:10])
    counts = {sep: sample.count(sep) for sep in [",", ";", "\t", "|"]}
    return max(counts, key=counts.get) if counts else ","


def _read_head(path: Path, nbytes: int = 1_000_000) -> str:
    with path.open("rb") as f:
        data = f.read(nbytes)
    return data.decode("utf-8-sig", errors="replace")


def _estimate_csv_rows(path: Path, sample_text: str) -> int | str:
    lines = [line for line in sample_text.splitlines() if line.strip()]
    if len(lines) < 2:
        return ""
    avg = sum(len(line.encode("utf-8", errors="ignore")) + 1 for line in lines) / len(lines)
    if avg <= 0:
        return ""
    return max(0, int(path.stat().st_size / avg) - 1)


def _read_csv_sample(path: Path, rows: int = 1000) -> tuple[pd.DataFrame, str, str]:
    text = _read_head(path, 1_000_000)
    delimiter = _delimiter_from_sample(text)
    try:
        df = pd.read_csv(path, sep=delimiter, nrows=rows, engine="python", on_bad_lines="skip")
    except Exception:
        try:
            df = pd.read_csv(path, nrows=rows, engine="python", on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(), delimiter, text[:500]
    return df, delimiter, text[:500]


def _read_json_sample(path: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    text = _read_head(path, 1_000_000)
    keys: dict[str, Any] = {}
    try:
        obj = json.loads(text if path.stat().st_size <= 1_000_000 else text.rsplit("\n", 1)[0])
    except Exception:
        try:
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace")) if path.stat().st_size <= 5_000_000 else None
        except Exception:
            obj = None
    if isinstance(obj, dict):
        keys = {"top_level_keys": list(obj.keys())[:50]}
        for value in obj.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return pd.DataFrame(value[:1000]), keys, text[:500]
        return pd.DataFrame([obj]), keys, text[:500]
    if isinstance(obj, list):
        keys = {"list_length_if_loaded": len(obj)}
        if obj and isinstance(obj[0], dict):
            return pd.DataFrame(obj[:1000]), keys, text[:500]
    return pd.DataFrame(), keys, text[:500]


def _read_parquet_profile(path: Path) -> tuple[pd.DataFrame, int | str, list[str], str]:
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        row_count = pf.metadata.num_rows
        columns = pf.schema.names
        if path.stat().st_size <= 100 * 1024 * 1024:
            df = pd.read_parquet(path)
        else:
            table = pf.read_row_group(0)
            df = table.to_pandas().head(1000)
        return df, row_count, columns, "ok"
    except Exception as exc:
        try:
            df = pd.read_parquet(path)
            return df, len(df), list(df.columns), f"ok_no_pyarrow_metadata: {exc!r}"
        except Exception as inner:
            return pd.DataFrame(), "", [], f"failed: {inner!r}"


def _read_excel_sample(path: Path) -> tuple[pd.DataFrame, str]:
    if path.stat().st_size > 20 * 1024 * 1024:
        try:
            excel = pd.ExcelFile(path)
            return pd.DataFrame({"sheet_name": excel.sheet_names}), "sheet_names_only_large_xlsx"
        except Exception as exc:
            return pd.DataFrame(), f"failed_sheet_names: {exc!r}"
    try:
        excel = pd.ExcelFile(path)
        if not excel.sheet_names:
            return pd.DataFrame(), "no_sheets"
        df = pd.read_excel(path, sheet_name=excel.sheet_names[0], nrows=100)
        df["_sheet_name"] = excel.sheet_names[0]
        return df, f"sheets={','.join(excel.sheet_names[:20])}"
    except Exception as exc:
        return pd.DataFrame(), f"failed: {exc!r}"


def _profile_zip(path: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
        rows = [
            {
                "member_file": info.filename,
                "compressed_size_mb": info.compress_size / 1024 / 1024,
                "uncompressed_size_mb": info.file_size / 1024 / 1024,
                "extension": Path(info.filename).suffix.lower(),
            }
            for info in infos[:5000]
        ]
        payload = {
            "member_count": len(infos),
            "compressed_members_mb": round(sum(i.compress_size for i in infos) / 1024 / 1024, 3),
            "uncompressed_members_mb": round(sum(i.file_size for i in infos) / 1024 / 1024, 3),
            "members_sample": [i.filename for i in infos[:20]],
        }
        return pd.DataFrame(rows), payload, "zip_inventory_only"
    except Exception as exc:
        return pd.DataFrame(), {}, f"zip_failed: {exc!r}"


def _xml_top_tags(path: Path) -> tuple[pd.DataFrame, str]:
    text = _read_head(path, 1_000_000)
    tags = re.findall(r"<(?:[A-Za-z_][\\w:.-]*:)?([A-Za-z_][\\w.-]*)\\b", text)
    counts = Counter(tags)
    df = pd.DataFrame([{"tag": key, "sample_count": value} for key, value in counts.most_common(50)])
    return df, f"top_xml_tags={','.join(counts.keys())[:300]}"


def _infer_time_columns(columns: list[str]) -> list[str]:
    out = []
    for col in columns:
        lower = col.lower()
        if any(token in lower for token in ("timestamp", "datetime", "time_period", "date", "trading day", "delivery")):
            out.append(col)
    return out


def _infer_availability_columns(columns: list[str]) -> list[str]:
    return [col for col in columns if "available_at" in col.lower() or "fetched_at" in col.lower() or "publication" in col.lower()]


def _infer_zone_columns(columns: list[str]) -> list[str]:
    return [col for col in columns if col.lower() in {"zone", "country_code", "geo", "geo_query", "geography", "area"} or "country" in col.lower()]


def _infer_value_columns(columns: list[str]) -> list[str]:
    tokens = ("price", "value", "temperature", "wind", "radiation", "cloud", "precipitation", "proxy", "demand", "generation", "capacity", "emissions", "intensity", "load")
    return [col for col in columns if any(token in col.lower() for token in tokens)]


def infer_unit(name: str) -> str:
    lower = name.lower()
    if "eur_mwh" in lower or "eur/mwh" in lower or "€/mwh" in lower:
        return "EUR/MWh"
    if "temperature" in lower:
        return "degC"
    if "wind_speed" in lower:
        return "km/h or m/s per source metadata"
    if "radiation" in lower:
        return "W/m2"
    if "precipitation" in lower:
        return "mm"
    if "cloud" in lower or "share" in lower or "pct" in lower:
        return "percent"
    if "gco2" in lower or "intensity" in lower:
        return "gCO2/kWh"
    if "gwh" in lower:
        return "GWh"
    if lower in {"value"}:
        return "source_native_unit"
    return ""


def infer_semantic_role(name: str, sample: pd.Series | None = None) -> str:
    lower = name.lower()
    if "price_eur_mwh" in lower or "daily price" in lower:
        return "target_price"
    if "timestamp_utc" == lower or (("timestamp" in lower or lower.endswith("date")) and "available" not in lower):
        return "timestamp_validity"
    if "available_at" in lower or "fetched_at" in lower:
        return "timestamp_availability"
    if lower in {"zone", "country_code", "geography", "geo_query", "area"}:
        return "zone"
    if any(token in lower for token in ("temperature", "wind_speed", "shortwave", "cloud", "precipitation")):
        return "weather"
    if "gas_proxy" in lower or "mibgas" in lower or "pvb" in lower:
        return "fuel_price"
    if "load" in lower:
        return "load"
    if "renewable" in lower or "solar" in lower or "wind" in lower and "speed" not in lower:
        return "renewable_generation"
    if "hydro" in lower:
        return "hydro"
    if "ntc" in lower or "interconnection" in lower or "flowbased" in lower:
        return "interconnection"
    if "capacity" in lower or "capacit" in lower:
        return "capacity"
    if "demand" in lower:
        return "demand"
    if "emission" in lower:
        return "emissions"
    if "intensity" in lower:
        return "carbon_intensity"
    if any(token in lower for token in ("scenario", "year", "month", "time_period")):
        return "scenario"
    if lower in {"source", "raw_file", "dataset", "dataset_label", "unit", "notes", "file_path"}:
        return "source_identifier" if lower in {"source", "raw_file", "dataset"} else "metadata"
    if "generation" in lower:
        return "generation"
    return "unknown"


def _suggest_transform(role: str, col: str) -> str:
    if role == "target_price":
        return "align by zone/timestamp; create lags and rolling statistics using available_at_utc"
    if role == "timestamp_validity":
        return "parse timezone-aware UTC; join on hourly grid"
    if role == "timestamp_availability":
        return "enforce available_at_utc <= simulated_as_of_utc"
    if role == "weather":
        return "zone-hour join; add nonlinear renewable proxies"
    if role == "fuel_price":
        return "forward-fill latest legally available daily value; add rolling means and changes"
    if role in {"generation", "renewable_generation", "demand", "capacity", "emissions", "carbon_intensity", "scenario"}:
        return "aggregate to yearly/monthly context; use only as long-term/static context"
    return ""


def _column_dictionary_rows(dataset_id: str, path: Path, df: pd.DataFrame, full_count: int | str = "") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df is None or df.empty:
        return rows
    row_count = int(len(df))
    for col in df.columns:
        s = df[col]
        s_text = s.map(lambda value: json.dumps(value, default=str, ensure_ascii=False) if isinstance(value, (dict, list)) else value)
        role = infer_semantic_role(str(col), s)
        numeric = pd.to_numeric(s_text, errors="coerce")
        parsed_time = pd.to_datetime(s, utc=True, errors="coerce") if role in {"timestamp_validity", "timestamp_availability", "scenario"} or "date" in str(col).lower() else None
        non_null = s_text.dropna()
        missing = int(s.isna().sum())
        sample_values = [str(v)[:80] for v in non_null.astype(str).head(5).tolist()]
        inferred_type = "numeric" if numeric.notna().sum() >= max(1, row_count // 2) else "datetime" if parsed_time is not None and parsed_time.notna().sum() >= max(1, row_count // 2) else "string"
        min_value = ""
        max_value = ""
        if inferred_type == "numeric":
            min_value = _safe_float(numeric.min())
            max_value = _safe_float(numeric.max())
        elif inferred_type == "datetime" and parsed_time is not None:
            min_value = parsed_time.min().isoformat() if parsed_time.notna().any() else ""
            max_value = parsed_time.max().isoformat() if parsed_time.notna().any() else ""
        elif not non_null.empty:
            min_value = str(non_null.astype(str).min())[:120]
            max_value = str(non_null.astype(str).max())[:120]
        rows.append(
            {
                "dataset_id": dataset_id,
                "file_path": _rel(path),
                "column_name": str(col),
                "inferred_type": inferred_type,
                "pandas_dtype_or_physical_type": str(s.dtype),
                "nullable": bool(s.isna().any()),
                "missing_count": missing,
                "missing_pct": float(missing / row_count) if row_count else 0,
                "unique_count_estimate": int(s_text.astype(str).nunique(dropna=True)),
                "min_value": min_value,
                "max_value": max_value,
                "mean_value_if_numeric": _safe_float(numeric.mean()) if inferred_type == "numeric" else "",
                "std_value_if_numeric": _safe_float(numeric.std()) if inferred_type == "numeric" else "",
                "sample_values": _as_text_list(sample_values, 5),
                "inferred_unit": infer_unit(str(col)),
                "inferred_semantic_role": role,
                "feature_candidate": role in {"weather", "fuel_price", "load", "generation", "renewable_generation", "hydro", "interconnection", "capacity", "demand", "emissions", "carbon_intensity", "scenario"},
                "target_candidate": role == "target_price",
                "join_key_candidate": role in {"timestamp_validity", "zone"} or str(col).lower() in {"year", "month", "date"},
                "timestamp_candidate": role == "timestamp_validity",
                "availability_candidate": role == "timestamp_availability",
                "leakage_risk": "high" if role == "target_price" else "medium" if role == "timestamp_validity" else "low",
                "suggested_transformation": _suggest_transform(role, str(col)),
                "notes": f"profiled_rows={row_count}; full_rows={full_count}" if full_count != "" else f"profiled_rows={row_count}",
            }
        )
    return rows


def _date_range(df: pd.DataFrame, columns: list[str]) -> tuple[str, str]:
    if "timestamp_utc" in df.columns:
        columns = ["timestamp_utc"]
    mins: list[pd.Timestamp] = []
    maxs: list[pd.Timestamp] = []
    for col in columns:
        try:
            parsed = pd.to_datetime(df[col], utc=True, errors="coerce")
        except Exception:
            continue
        if parsed.notna().any():
            mins.append(parsed.min())
            maxs.append(parsed.max())
    if not mins:
        return "", ""
    return min(mins).isoformat(), max(maxs).isoformat()


def _zones_detected(df: pd.DataFrame, zone_cols: list[str]) -> str:
    zones: list[str] = []
    for col in zone_cols:
        try:
            zones.extend([str(v) for v in df[col].dropna().unique().tolist()[:30]])
        except Exception:
            continue
    return _as_text_list(sorted(set(zones)), 60)


def _resolution_detected(df: pd.DataFrame, time_cols: list[str]) -> str:
    for col in time_cols:
        try:
            parsed = pd.to_datetime(df[col], utc=True, errors="coerce").dropna().sort_values()
        except Exception:
            continue
        if len(parsed) < 3:
            continue
        diffs = parsed.diff().dropna()
        diffs = diffs[diffs > pd.Timedelta(0)]
        if not diffs.empty:
            mode = diffs.mode().iloc[0]
            if mode == pd.Timedelta(hours=1):
                return "hourly"
            if mode == pd.Timedelta(minutes=15):
                return "15min"
            if pd.Timedelta(days=27) <= mode <= pd.Timedelta(days=32):
                return "monthly"
            if mode == pd.Timedelta(days=1):
                return "daily"
            return str(mode)
    return ""


def profile_file(path: Path, decisions: dict[str, dict[str, Any]]) -> FileProfile:
    source = infer_source(path)
    layer = infer_layer(path)
    dataset_id = _dataset_id(path)
    file_type = _file_type(path)
    size_mb = path.stat().st_size / 1024 / 1024
    defaults = _source_defaults(source, decisions)
    sample: pd.DataFrame | None = None
    parsing_status = "not_profiled"
    notes = ""
    row_count: int | str = ""
    columns: list[str] = []

    try:
        if path.suffix.lower() == ".parquet":
            sample, row_count, columns, parsing_status = _read_parquet_profile(path)
        elif path.suffix.lower() in {".csv", ".txt"}:
            sample, delimiter, text_head = _read_csv_sample(path)
            row_count = _estimate_csv_rows(path, text_head)
            columns = [str(c) for c in sample.columns]
            parsing_status = "sampled_csv" if not sample.empty else "failed_or_empty_csv"
            notes = f"delimiter={delimiter}"
        elif path.suffix.lower() == ".json":
            sample, payload, text_head = _read_json_sample(path)
            row_count = payload.get("list_length_if_loaded", len(sample) if not sample.empty else "")
            columns = [str(c) for c in sample.columns]
            parsing_status = "sampled_json" if not sample.empty else "json_metadata_only"
            notes = json.dumps(payload, default=str)[:500]
        elif path.suffix.lower() in {".xml"}:
            sample, notes = _xml_top_tags(path)
            row_count = ""
            columns = [str(c) for c in sample.columns]
            parsing_status = "sampled_xml_tags"
        elif path.suffix.lower() in {".xlsx", ".xls"}:
            sample, notes = _read_excel_sample(path)
            row_count = len(sample) if sample is not None and not sample.empty else ""
            columns = [str(c) for c in sample.columns] if sample is not None else []
            parsing_status = "sampled_xlsx" if sample is not None and not sample.empty else "xlsx_metadata_only"
        elif path.suffix.lower() == ".zip":
            sample, payload, notes = _profile_zip(path)
            row_count = payload.get("member_count", "")
            columns = [str(c) for c in sample.columns]
            parsing_status = "zip_inventory_only"
            notes = f"{notes}; {json.dumps(payload, default=str)[:700]}"
        elif path.suffix.lower() in {".md", ".yaml", ".yml"}:
            text = _read_head(path, 200_000)
            sample = pd.DataFrame({"line": text.splitlines()[:200]})
            row_count = len(sample)
            columns = ["line"]
            parsing_status = "text_sample"
        else:
            sample = pd.DataFrame()
            parsing_status = "metadata_only"
    except Exception as exc:
        sample = pd.DataFrame()
        parsing_status = "failed"
        notes = repr(exc)

    if sample is None:
        sample = pd.DataFrame()
    columns = columns or [str(c) for c in sample.columns]
    time_cols = _infer_time_columns(columns)
    avail_cols = _infer_availability_columns(columns)
    zone_cols = _infer_zone_columns(columns)
    value_cols = _infer_value_columns(columns)
    date_min, date_max = _date_range(sample, time_cols) if not sample.empty else ("", "")
    units = sorted({infer_unit(col) for col in columns if infer_unit(col)})
    quality_status = "ok" if parsing_status.startswith(("ok", "sampled", "zip", "text")) else "limited"
    if source == "electricity_maps":
        defaults["final_model_allowed"] = False
        defaults["use_for_eval_model"] = False
        defaults["license_risk"] = "high"

    catalog_row = {
        "dataset_id": dataset_id,
        "source": source,
        "layer": layer,
        "file_path": _rel(path),
        "file_type": file_type,
        "file_size_mb": round(size_mb, 6),
        "row_count_estimate": row_count,
        "column_count": len(columns),
        "columns": _as_text_list(columns, 120),
        "timestamp_columns": _as_text_list(time_cols),
        "availability_columns": _as_text_list(avail_cols),
        "zone_columns": _as_text_list(zone_cols),
        "value_columns": _as_text_list(value_cols),
        "date_range_min": date_min,
        "date_range_max": date_max,
        "zones_detected": _zones_detected(sample, zone_cols) if not sample.empty else "",
        "resolution_detected": _resolution_detected(sample, time_cols) if not sample.empty else "",
        "units_detected": _as_text_list(units),
        **defaults,
        "parsing_status": parsing_status,
        "quality_status": quality_status,
        "notes": notes[:1200],
    }
    return FileProfile(catalog_row, _column_dictionary_rows(dataset_id, path, sample, row_count), sample)


def discover_files() -> list[Path]:
    roots = [DATA_DIR, DATA_RAW_DIR, DATA_RAW_AUDIT_DIR]
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.name.startswith("."):
                continue
            if path in CATALOG_OUTPUTS or CATALOG_DIR in path.parents:
                continue
            files.append(path)
    return sorted(set(files), key=lambda p: _rel(p))


def build_file_inventory(files: list[Path], decisions: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for path in files:
        source = infer_source(path)
        rows.append(
            {
                "dataset_id": _dataset_id(path),
                "source": source,
                "layer": infer_layer(path),
                "file_path": _rel(path),
                "file_type": _file_type(path),
                "file_size_mb": round(path.stat().st_size / 1024 / 1024, 6),
                "modified_at_utc": pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat(),
                "source_decision": _source_defaults(source, decisions)["source_decision"],
            }
        )
    return pd.DataFrame(rows)


def _profile_should_include_columns(path: Path) -> bool:
    if path.suffix.lower() in {".zip", ".pdf"}:
        return False
    return True


def build_catalog() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    decisions = _read_decisions()
    files = discover_files()
    inventory = build_file_inventory(files, decisions)
    inventory.to_csv(CATALOG_DIR / "file_inventory.csv", index=False)

    catalog_rows: list[dict[str, Any]] = []
    column_rows: list[dict[str, Any]] = []
    issues: list[str] = []
    for path in files:
        profile = profile_file(path, decisions)
        catalog_rows.append(profile.catalog_row)
        if _profile_should_include_columns(path):
            column_rows.extend(profile.column_rows)
        if profile.catalog_row["parsing_status"] == "failed":
            issues.append(f"- `{_rel(path)}`: {profile.catalog_row['notes']}")

    catalog = pd.DataFrame(catalog_rows, columns=CATALOG_COLUMNS)
    dictionary = pd.DataFrame(column_rows, columns=COLUMN_DICTIONARY_COLUMNS)
    catalog.to_csv(METADATA_DIR / "dataset_catalog.csv", index=False)
    dictionary.to_csv(METADATA_DIR / "column_dictionary.csv", index=False)
    write_json(METADATA_DIR / "dataset_catalog.json", catalog.to_dict(orient="records"))
    _write_catalog_markdown(catalog, inventory)
    _write_column_dictionary_markdown(dictionary)
    if issues:
        (CATALOG_DIR / "catalog_issues.md").write_text("# Dataset Catalog Issues\n\n" + "\n".join(issues) + "\n", encoding="utf-8")
    else:
        (CATALOG_DIR / "catalog_issues.md").write_text("# Dataset Catalog Issues\n\nNo blocking catalog issues.\n", encoding="utf-8")
    return catalog, dictionary, inventory


def _write_catalog_markdown(catalog: pd.DataFrame, inventory: pd.DataFrame) -> None:
    counts = catalog["layer"].value_counts().to_dict() if not catalog.empty else {}
    by_source = catalog["source"].value_counts().head(20).to_dict() if not catalog.empty else {}
    lines = [
        "# Dataset Catalog",
        "",
        f"- files inventoried: {len(inventory)}",
        f"- logical/file datasets cataloged: {len(catalog)}",
        f"- layers: {counts}",
        f"- top sources: {by_source}",
        "",
        "## Core Clean Files",
        "",
    ]
    core = catalog[catalog["file_path"].isin(_rel(path) for path in CORE_FILES)]
    if core.empty:
        lines.append("No core files found.")
    else:
        lines.append(core[["dataset_id", "source", "layer", "file_path", "row_count_estimate", "source_decision"]].to_markdown(index=False))
    lines.extend(["", "## Source Decisions", ""])
    if "source_decision" in catalog:
        lines.append(catalog.groupby(["source", "source_decision"]).size().reset_index(name="datasets").to_markdown(index=False))
    (METADATA_DIR / "dataset_catalog.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CATALOG_DIR / "dataset_catalog_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_column_dictionary_markdown(dictionary: pd.DataFrame) -> None:
    role_counts = dictionary["inferred_semantic_role"].value_counts().to_dict() if not dictionary.empty else {}
    lines = [
        "# Column Dictionary",
        "",
        f"- dataset-column entries: {len(dictionary)}",
        f"- semantic role counts: {role_counts}",
        "",
        "## Important Columns",
        "",
    ]
    important = dictionary[dictionary["inferred_semantic_role"].isin(["target_price", "timestamp_validity", "timestamp_availability", "weather", "fuel_price", "demand", "generation", "capacity", "emissions", "carbon_intensity"])].head(200)
    lines.append(important[["dataset_id", "column_name", "inferred_semantic_role", "inferred_unit", "leakage_risk"]].to_markdown(index=False) if not important.empty else "None detected.")
    text = "\n".join(lines) + "\n"
    (METADATA_DIR / "column_dictionary.md").write_text(text, encoding="utf-8")
    (CATALOG_DIR / "column_dictionary_report.md").write_text(text, encoding="utf-8")


def build_usability_matrix(catalog: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in catalog.to_dict(orient="records"):
        file_path = str(row["file_path"])
        source = str(row["source"])
        layer = str(row["layer"])
        decision = str(row.get("source_decision", ""))
        allowed = bool(row.get("final_model_allowed", True))
        has_time = bool(str(row.get("timestamp_columns", "")))
        has_avail = bool(str(row.get("availability_columns", "")))
        has_values = bool(str(row.get("value_columns", "")))
        rec = "skip"
        priority = "skip"
        reason = "not used by current modeling layer"
        blockers = ""
        required_cleaning = ""
        eval_train = eval_infer = validation = long_term = eda = cross = private = False
        availability_logic = "not applicable"
        leakage_constraints = "do not use unless availability is explicit or deterministic"

        if source == "electricity_maps" or layer == "private_benchmark":
            private = True
            rec = "private_benchmark_only"
            priority = "skip"
            reason = "Electricity Maps is audit/private benchmark only by default due to ML-training/redistribution risk."
            blockers = "license/TOS risk for final ML data"
        elif file_path == "data/prices.parquet":
            eval_train = eval_infer = validation = eda = True
            rec = "use_now"
            priority = "critical"
            reason = "official cleaned hourly price history and legal known price curves for lag features"
            availability_logic = "ENTSO-E/backup day-ahead curves carry available_at_utc; enforce <= simulated as-of"
            leakage_constraints = "future delivery timestamps are allowed only when available_at_utc is before the as-of"
        elif file_path == "data/weather.parquet":
            eval_train = eval_infer = validation = eda = True
            rec = "use_now"
            priority = "critical"
            reason = "cleaned Open-Meteo forecast features include evaluation-window forecast issued before AS_OF_UTC"
            availability_logic = "forecast rows use fetched/issued time as available_at_utc"
        elif file_path == "data/fuel_features.parquet":
            eval_train = eval_infer = validation = eda = True
            rec = "use_now"
            priority = "high"
            reason = "daily MIBGAS gas proxy with conservative availability timestamps"
            availability_logic = "gas day + 1 day 21:30 Europe/Madrid converted to UTC"
        elif file_path in {"data/feature_store_de_lu.parquet", "data/feature_store_es.parquet"}:
            eval_infer = validation = eda = True
            rec = "use_now"
            priority = "critical"
            reason = "offline 24-row evaluation feature store for one target zone"
            availability_logic = "all rows stamped at official AS_OF_UTC"
        elif file_path.startswith("data/long_term_") or layer == "long_term" or source in {"ember", "eurostat", "eraa_2025"}:
            long_term = eda = True
            rec = "long_term_only"
            priority = "medium" if source in {"ember", "eurostat"} else "low"
            reason = "annual/monthly/scenario context; not a short-term hourly target driver without additional feature design"
            required_cleaning = "aggregate or select stable context variables before joining to model matrices"
            availability_logic = "static/context data; use only where available_at_utc exists or treat as notebook context"
        elif layer in {"metadata", "raw_audit"}:
            eda = True
            rec = "skip"
            priority = "skip"
            reason = "audit/metadata only; useful for reproducibility and documentation"
            if "price_crosscheck" in file_path:
                cross = True
                reason = "price cross-check audit table; useful for QA, not final model input"
        elif source in {"omie", "energy_charts"}:
            cross = eda = True
            rec = "use_after_cleaning"
            priority = "medium"
            reason = "price backup/cross-check source"
            required_cleaning = "use existing cleaners and compare against ENTSO-E before modeling"
            availability_logic = "day-ahead publication assumptions or source timestamps"
        elif layer == "clean" and has_time and has_values and allowed:
            eval_train = validation = eda = True
            rec = "use_after_cleaning"
            priority = "medium"
            reason = "clean/time-indexed data with values, but not a named MVP source"
        elif layer == "manual":
            eda = True
            rec = "use_after_cleaning"
            priority = "low"
            reason = "manual intake copy; canonical cleaned or routed copy should be used instead"
            required_cleaning = "route through manual ingest and source-specific parser"
        elif layer == "raw" and has_time and has_values and allowed:
            eda = True
            rec = "use_after_cleaning"
            priority = "low"
            reason = "raw parseable file; use cleaned outputs rather than raw snapshots for notebook/model"
            required_cleaning = "deduplicate snapshots and enforce available_at_utc"
        else:
            blockers = "unclear schema or no directly useful time/value columns"

        if not allowed and not private:
            rec = "skip"
            priority = "skip"
            blockers = (blockers + "; " if blockers else "") + "not allowed for final model"

        rows.append(
            {
                "dataset_id": row["dataset_id"],
                "source": source,
                "file_path": file_path,
                "usable_for_eval_training": eval_train,
                "usable_for_eval_inference": eval_infer,
                "usable_for_validation": validation,
                "usable_for_long_term": long_term,
                "usable_for_notebook_eda": eda,
                "usable_for_cross_check": cross,
                "usable_for_private_benchmark_only": private,
                "reason": reason,
                "blockers": blockers,
                "required_cleaning": required_cleaning,
                "leakage_constraints": leakage_constraints,
                "availability_logic": availability_logic,
                "recommended_action": rec,
                "priority": priority,
            }
        )
    usability = pd.DataFrame(rows, columns=USABILITY_COLUMNS)
    usability.to_csv(METADATA_DIR / "dataset_usability_matrix.csv", index=False)
    _write_usability_markdown(usability)
    return usability


def _write_usability_markdown(usability: pd.DataFrame) -> None:
    lines = [
        "# Dataset Usability Matrix",
        "",
        f"- rows: {len(usability)}",
        f"- recommended actions: {usability['recommended_action'].value_counts().to_dict() if not usability.empty else {}}",
        f"- priorities: {usability['priority'].value_counts().to_dict() if not usability.empty else {}}",
        "",
        "## Critical/High Use",
        "",
    ]
    high = usability[usability["priority"].isin(["critical", "high"])].head(100)
    lines.append(high[["dataset_id", "source", "file_path", "recommended_action", "priority", "reason"]].to_markdown(index=False) if not high.empty else "None.")
    lines.extend(["", "## Private Benchmark", ""])
    private = usability[usability["usable_for_private_benchmark_only"]]
    lines.append(private[["dataset_id", "source", "file_path", "recommended_action", "reason"]].head(80).to_markdown(index=False) if not private.empty else "None.")
    text = "\n".join(lines) + "\n"
    (METADATA_DIR / "dataset_usability_matrix.md").write_text(text, encoding="utf-8")
    (CATALOG_DIR / "usability_report.md").write_text(text, encoding="utf-8")


def _feature(
    name: str,
    dataset: str,
    cols: list[str],
    family: str,
    zones: str,
    short: str,
    long: str,
    direction_de: str,
    direction_es: str,
    formula: str,
    difficulty: str,
    priority: str,
    mvp: bool = False,
    stretch: bool = False,
    leakage: str = "low",
    availability: str = "source available_at_utc <= simulated_as_of_utc",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "feature_name": name,
        "source_dataset": dataset,
        "source_columns": "|".join(cols),
        "feature_family": family,
        "zones_supported": zones,
        "short_term_usefulness": short,
        "long_term_usefulness": long,
        "expected_direction_de_lu": direction_de,
        "expected_direction_es": direction_es,
        "leakage_risk": leakage,
        "availability_requirement": availability,
        "transformation_formula": formula,
        "implementation_difficulty": difficulty,
        "priority": priority,
        "include_in_mvp": mvp,
        "include_in_stretch": stretch,
        "notes": notes,
    }


def build_feature_opportunities() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    price_cols = ["zone", "timestamp_utc", "price_eur_mwh", "available_at_utc"]
    for lag in [24, 48, 72, 168, 336]:
        rows.append(_feature(f"price_lag_{lag}h", "data/prices.parquet", price_cols, "price_lag", "DE-LU|ES", "high", "low", "positive autocorrelation", "positive autocorrelation", f"price_eur_mwh at timestamp_utc - {lag} hours if legally available", "low", "MVP", True))
    for days in [7, 14]:
        for stat in ["mean", "std"]:
            rows.append(_feature(f"rolling_{days}d_{stat}", "data/prices.parquet", price_cols, "volatility" if stat == "std" else "price_lag", "DE-LU|ES", "high", "low", "captures weekly regime", "captures weekly regime", f"rolling {days * 24} hourly {stat} over known prices", "low", "MVP", True))
    for name, formula in [
        ("previous_known_curve_same_local_hour_price", "latest Sunday/day-ahead curve price at same local hour before target"),
        ("previous_known_curve_mean", "mean of latest legally known 24h curve"),
        ("previous_known_curve_min", "min of latest legally known 24h curve"),
        ("previous_known_curve_max", "max of latest legally known 24h curve"),
        ("previous_known_curve_std", "std of latest legally known 24h curve"),
        ("previous_known_curve_cannibalization_depth", "curve daily mean minus same-hour solar-hour price"),
        ("prevday_to_target_delta_prior_h_4week", "mean prior 4-week delta from previous day same hour to target day same hour"),
        ("prevday_to_target_delta_prior_h_12week", "mean prior 12-week delta from previous day same hour to target day same hour"),
    ]:
        rows.append(_feature(name, "data/prices.parquet", price_cols, "previous_known_curve", "DE-LU|ES", "high", "low", "captures auction curve shape", "captures auction curve shape", formula, "medium", "MVP", True))
    weather_cols = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover", "precipitation"]
    for col in weather_cols:
        rows.append(_feature(col, "data/weather.parquet", ["zone", "timestamp_utc", col, "available_at_utc"], "weather", "DE-LU|ES", "high", "low", "load/renewables effect", "load/renewables effect", f"use Open-Meteo weighted zone-level {col}", "low", "MVP", True))
    rows.extend(
        [
            _feature("wind_speed_100m_cubed_capped", "data/weather.parquet", ["wind_speed_100m"], "renewable_proxy", "DE-LU|ES", "high", "low", "higher wind lowers prices", "higher wind lowers prices", "clip wind_speed_100m then cube as wind power proxy", "low", "MVP", True),
            _feature("solar_proxy", "data/weather.parquet", ["shortwave_radiation", "cloud_cover", "local_hour"], "renewable_proxy", "DE-LU|ES", "high", "low", "higher solar lowers midday prices", "higher solar strongly lowers midday prices", "shortwave_radiation * (1 - cloud_cover/100) with daylight/hour interactions", "low", "MVP", True),
            _feature("wind_proxy", "data/weather.parquet", ["wind_speed_100m"], "renewable_proxy", "DE-LU|ES", "high", "low", "higher wind lowers prices", "higher wind lowers prices", "capped cubic wind speed", "low", "MVP", True),
            _feature("residual_load_proxy", "data/weather.parquet", ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover"], "residual_load_proxy", "DE-LU|ES", "high", "low", "higher residual load raises prices", "higher residual load raises prices", "temperature load proxy minus solar_proxy minus wind_proxy", "medium", "MVP", True),
            _feature("renewable_share_proxy", "data/weather.parquet", ["wind_speed_100m", "shortwave_radiation", "cloud_cover"], "renewable_proxy", "DE-LU|ES", "high", "low", "higher share lowers prices", "higher share lowers prices", "(solar_proxy + wind_proxy) normalized by seasonal rolling max", "medium", "MVP", True),
        ]
    )
    for col in ["regional_gas_proxy", "gas_proxy_7d_mean", "gas_proxy_30d_mean"]:
        rows.append(_feature(col, "data/fuel_features.parquet", [col, "available_at_utc"], "fuel", "ES primary; DE-LU proxy", "medium", "medium", "higher gas raises marginal prices", "higher gas raises marginal prices", f"latest legally available daily {col}, forward-filled to hourly grid", "low", "MVP", True))
    long_features = [
        ("renewable_generation_share_trend", "data/long_term_ember.parquet", ["variable", "category", "value"], "scenario", "Germany|Spain", "low", "high", "higher renewables lowers average/solar-hour prices", "higher renewables lowers average/solar-hour prices", "renewable generation / total generation by year/month", "medium"),
        ("installed_capacity_by_fuel", "data/long_term_ember.parquet", ["category", "value", "unit"], "capacity", "Germany|Spain", "low", "high", "capacity mix context", "capacity mix context", "pivot installed-capacity endpoints by fuel category", "medium"),
        ("electricity_generation_by_fuel", "data/long_term_ember.parquet", ["variable", "category", "value"], "generation", "Germany|Spain", "low", "high", "fuel mix context", "fuel mix context", "pivot generation by fuel and geography", "medium"),
        ("demand_trend_index", "data/long_term_ember.parquet|data/long_term_eurostat.parquet", ["demand", "value"], "demand", "Germany|Spain", "low", "high", "demand growth raises prices", "demand growth raises prices", "normalize annual/monthly demand to 2024=100", "medium"),
        ("carbon_intensity_trend", "data/long_term_ember.parquet", ["intensity", "value"], "emissions", "Germany|Spain", "low", "high", "carbon intensity context", "carbon intensity context", "annual/monthly carbon intensity trend", "low"),
        ("heating_cooling_degree_day_trend", "data/long_term_eurostat.parquet", ["nrg_chdd_m", "value"], "demand", "DE|ES", "low", "medium", "temperature-driven demand context", "temperature-driven demand context", "monthly heating/cooling degree-day index", "medium"),
        ("adequacy_risk_proxy_from_eraa_if_available", "data_raw/eraa_2025/extracted/ERAA_2025_HourlyENSData", ["ENS_hourly_data"], "scenario", "Europe countries if parsed", "low", "high", "scarcity risk raises tails", "scarcity risk raises tails", "aggregate ERAA ENS by country/year/scenario once parser is added", "high"),
        ("interconnection_ntc_scenario_if_available", "data_raw/eraa_2025/extracted/ERAA_2025_NTCs", ["NTCs Consolidated"], "interconnection", "Europe borders", "low", "high", "higher import capacity lowers scarcity", "higher import capacity lowers scarcity", "extract NTC by border/year/scenario", "high"),
    ]
    for item in long_features:
        rows.append(_feature(*item, priority="long_term_only", mvp=False, stretch=True, availability="long-term/static context only", notes="long_term_only"))
    rows.extend(
        [
            _feature("entsoe_vs_omie_abs_diff_daily", "data_raw_audit/price_crosscheck/entsoe_vs_omie_energycharts.csv", ["mean_absolute_difference_eur_mwh"], "cross_check", "ES", "medium", "low", "data quality flag", "data quality flag", "daily MAE between ENTSO-E and OMIE", "low", "stretch", False, True),
            _feature("interval_width_hour_zone_prior_error", "future model residuals", ["residual", "local_hour", "zone"], "interval_calibration", "DE-LU|ES", "high", "low", "wider intervals in volatile hours", "wider intervals in volatile hours", "calibrate quantiles by recent residual volatility", "medium", "stretch", False, True),
        ]
    )
    features = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    features.to_csv(METADATA_DIR / "feature_opportunities.csv", index=False)
    _write_feature_markdown(features)
    return features


def _write_feature_markdown(features: pd.DataFrame) -> None:
    lines = [
        "# Feature Opportunities",
        "",
        f"- total features: {len(features)}",
        f"- MVP: {int(features['include_in_mvp'].sum())}",
        f"- stretch: {int(features['include_in_stretch'].sum())}",
        f"- families: {features['feature_family'].value_counts().to_dict()}",
        "",
        "## MVP Features",
        "",
        features[features["include_in_mvp"]][["feature_name", "source_dataset", "feature_family", "priority", "transformation_formula"]].to_markdown(index=False),
        "",
        "## Long-Term / Stretch Features",
        "",
        features[features["include_in_stretch"]][["feature_name", "source_dataset", "feature_family", "priority", "notes"]].to_markdown(index=False),
    ]
    text = "\n".join(lines) + "\n"
    (METADATA_DIR / "feature_opportunities.md").write_text(text, encoding="utf-8")
    (CATALOG_DIR / "feature_opportunity_report.md").write_text(text, encoding="utf-8")


def _key_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    candidates = []
    if {"zone", "timestamp_utc"}.issubset(df.columns):
        candidates.append(["zone", "timestamp_utc"])
    if {"date"}.issubset(df.columns):
        candidates.append(["date"])
    if {"timestamp_utc"}.issubset(df.columns):
        candidates.append(["timestamp_utc"])
    out = {}
    for keys in candidates:
        out["+".join(keys)] = int(df.duplicated(keys).sum())
    return out


def _frequency_summary(df: pd.DataFrame) -> str:
    if "timestamp_utc" not in df.columns:
        return "no timestamp_utc column"
    work = df.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    rows = []
    groups = work.groupby("zone") if "zone" in work.columns else [("all", work)]
    for zone, group in groups:
        ts = group["timestamp_utc"].dropna().drop_duplicates().sort_values()
        if len(ts) < 2:
            rows.append(f"{zone}: insufficient timestamps")
            continue
        diffs = ts.diff().dropna()
        mode = diffs.mode().iloc[0] if not diffs.empty else ""
        expected = int(((ts.max() - ts.min()) / mode) + 1) if mode not in {"", pd.NaT} and mode > pd.Timedelta(0) else ""
        missing = expected - len(ts) if isinstance(expected, int) else ""
        rows.append(f"{zone}: mode={mode}, min={ts.min()}, max={ts.max()}, observed={len(ts)}, expected={expected}, missing_steps={missing}")
    return "\n".join(rows)


def _missingness_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "empty"
    miss = pd.DataFrame({"column": df.columns, "missing": [int(df[c].isna().sum()) for c in df.columns], "missing_pct": [float(df[c].isna().mean()) for c in df.columns]})
    return miss.to_markdown(index=False)


def _value_range_table(df: pd.DataFrame) -> str:
    rows = []
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        if num.notna().sum():
            rows.append({"column": col, "min": num.min(), "max": num.max(), "mean": num.mean(), "std": num.std()})
    return pd.DataFrame(rows).to_markdown(index=False) if rows else "no numeric columns"


def _outliers(df: pd.DataFrame) -> str:
    rows = []
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        if num.notna().sum() < 20:
            continue
        q1, q3 = num.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        low, high = q1 - 3 * iqr, q3 + 3 * iqr
        count = int(((num < low) | (num > high)).sum())
        if count:
            rows.append({"column": col, "suspected_outliers_3iqr": count, "low_threshold": low, "high_threshold": high})
    return pd.DataFrame(rows).to_markdown(index=False) if rows else "no IQR outliers detected"


def _availability_check(df: pd.DataFrame) -> str:
    if "available_at_utc" not in df.columns:
        return "no available_at_utc column"
    available = pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce")
    bad_parse = int(available.isna().sum())
    after_asof = int((available > AS_OF_UTC).sum())
    return f"bad_parse={bad_parse}; rows_after_AS_OF_UTC={after_asof}; min={available.min() if available.notna().any() else ''}; max={available.max() if available.notna().any() else ''}"


def _schema_table(df: pd.DataFrame) -> str:
    return pd.DataFrame({"column": df.columns, "dtype": [str(df[c].dtype) for c in df.columns], "non_null": [int(df[c].notna().sum()) for c in df.columns]}).to_markdown(index=False)


def write_core_profiles() -> None:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    fs_cols: dict[str, list[str]] = {}
    for path in CORE_FILES:
        dataset_id = _dataset_id(path)
        if not path.exists():
            (PROFILE_DIR / f"{dataset_id}_profile.md").write_text(f"# {dataset_id}\n\nMissing: `{_rel(path)}`\n", encoding="utf-8")
            continue
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        source = infer_source(path)
        lines = [
            f"# Profile: {dataset_id}",
            "",
            f"- path: `{_rel(path)}`",
            f"- source: {source}",
            f"- row_count: {len(df)}",
            f"- column_count: {len(df.columns)}",
            "",
            "## Schema",
            "",
            _schema_table(df),
            "",
            "## First 5 Rows",
            "",
            "```text",
            df.head(5).to_string(index=False),
            "```",
            "",
            "## Last 5 Rows",
            "",
            "```text",
            df.tail(5).to_string(index=False),
            "```",
            "",
            "## Date Range",
            "",
            _frequency_summary(df),
            "",
            "## Zones",
            "",
            str(df["zone"].value_counts().to_dict()) if "zone" in df.columns else "no zone column",
            "",
            "## Units",
            "",
            _as_text_list(sorted({infer_unit(c) for c in df.columns if infer_unit(c)})) or "no units inferred from column names",
            "",
            "## Missingness",
            "",
            _missingness_table(df),
            "",
            "## Duplicate Keys",
            "",
            json.dumps(_key_duplicates(df), indent=2, default=str),
            "",
            "## Value Range Checks",
            "",
            _value_range_table(df),
            "",
            "## Suspected Outliers",
            "",
            _outliers(df),
            "",
            "## available_at_utc Check",
            "",
            _availability_check(df),
            "",
        ]
        if path.name == "prices.parquet":
            lines.extend(_profile_prices_details(df))
        elif path.name == "weather.parquet":
            lines.extend(_profile_weather_details(df))
        elif path.name == "fuel_features.parquet":
            lines.extend(_profile_fuel_details(df))
        elif path.name.startswith("feature_store_"):
            fs_cols[path.name] = list(df.columns)
            lines.extend(_profile_feature_store_details(df, path.name))
        else:
            lines.extend(["## Recommended Uses", "", "Long-term/context only." if "long_term" in path.name else "Notebook/model support file.", ""])
        lines.extend(["## Known Limitations", "", _known_limitations(path, df), ""])
        (PROFILE_DIR / f"{dataset_id}_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if fs_cols.get("feature_store_de_lu.parquet") != fs_cols.get("feature_store_es.parquet"):
        (PROFILE_DIR / "feature_store_column_mismatch.md").write_text("Feature store columns differ.\n", encoding="utf-8")


def _profile_prices_details(df: pd.DataFrame) -> list[str]:
    by_source = df["source"].value_counts().to_dict() if "source" in df else {}
    by_zone = df["zone"].value_counts().to_dict() if "zone" in df else {}
    zone_range = df.groupby("zone")["timestamp_utc"].agg(["min", "max", "count"]).reset_index().to_markdown(index=False) if "zone" in df else "no zone"
    price_range = df.groupby("zone")["price_eur_mwh"].agg(["min", "max", "mean", "std"]).reset_index().to_markdown(index=False) if {"zone", "price_eur_mwh"}.issubset(df.columns) else "no price"
    negative = df.loc[pd.to_numeric(df.get("price_eur_mwh"), errors="coerce") < 0].groupby("zone").size().to_dict() if {"zone", "price_eur_mwh"}.issubset(df.columns) else {}
    agg_stats = df.groupby(["source", "aggregated_from_15min_flag"]).size().reset_index(name="rows").to_markdown(index=False) if "aggregated_from_15min_flag" in df else "not available"
    return [
        "## Price-Specific Checks",
        "",
        f"- row_counts_by_source: {by_source}",
        f"- row_counts_by_zone: {by_zone}",
        f"- duplicate zone+timestamp rows: {int(df.duplicated(['zone', 'timestamp_utc']).sum()) if {'zone', 'timestamp_utc'}.issubset(df.columns) else 'n/a'}",
        "",
        "### Min/Max Timestamp By Zone",
        "",
        zone_range,
        "",
        "### Price Range By Zone",
        "",
        price_range,
        "",
        f"- negative_price_count_by_zone: {negative}",
        "",
        "### Hourly Continuity",
        "",
        _frequency_summary(df),
        "",
        "### Post-Oct-2025 Aggregation Flag Statistics",
        "",
        agg_stats,
        "",
        "### ENTSO-E Dominance / Fallback Gap Fills",
        "",
        f"ENTSO-E rows: {by_source.get('entsoe', 0)}; backup/fallback rows: {sum(v for k, v in by_source.items() if k != 'entsoe')}",
        "",
        "## Recommended Uses",
        "",
        "Safe for evaluation-model lag/curve features when joined with available_at_utc checks. ENTSO-E is primary; OMIE/Energy-Charts only fill cross-check/fallback gaps.",
        "",
    ]


def _profile_weather_details(df: pd.DataFrame) -> list[str]:
    variables = [c for c in ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover", "precipitation"] if c in df.columns]
    model_counts = df["forecast_model"].value_counts().to_dict() if "forecast_model" in df else {}
    return [
        "## Weather-Specific Checks",
        "",
        f"- row_counts_by_zone: {df['zone'].value_counts().to_dict() if 'zone' in df else {}}",
        f"- variables_present: {variables}",
        f"- forecast_model_counts: {model_counts}",
        "",
        "### Missingness By Weather Variable",
        "",
        pd.DataFrame({"variable": variables, "missing": [int(df[c].isna().sum()) for c in variables], "missing_pct": [float(df[c].isna().mean()) for c in variables]}).to_markdown(index=False) if variables else "no weather variables",
        "",
        "## Recommended Uses",
        "",
        "Safe for evaluation inference because final-window forecast rows are future-valid but issued/fetched before AS_OF_UTC.",
        "",
    ]


def _profile_fuel_details(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if "gas_proxy" in c or c == "regional_gas_proxy"]
    return [
        "## Fuel-Specific Checks",
        "",
        f"- gas_proxy_columns: {cols}",
        f"- date_range: {df['date'].min() if 'date' in df else ''} to {df['date'].max() if 'date' in df else ''}",
        f"- max_available_at_utc <= AS_OF_UTC: {bool(pd.to_datetime(df['available_at_utc'], utc=True).max() <= AS_OF_UTC) if 'available_at_utc' in df else False}",
        "",
        "## Recommended Uses",
        "",
        "Safe as optional daily fuel proxy after forward-fill to hourly grid with available_at_utc checks.",
        "",
    ]


def _profile_feature_store_details(df: pd.DataFrame, name: str) -> list[str]:
    target_grid_ok = False
    if "timestamp_utc" in df.columns:
        ts = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        target_grid_ok = len(df) == 24 and ts.min() == EVAL_START_UTC and ts.max() == EVAL_END_UTC and ts.nunique() == 24
    all_na = [c for c in df.columns if df[c].isna().all()]
    has_na = [c for c in df.columns if df[c].isna().any()]
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    return [
        "## Feature-Store Checks",
        "",
        f"- exactly_24_rows: {len(df) == 24}",
        f"- official_target_grid_match: {target_grid_ok}",
        f"- no_nans: {not has_na}",
        f"- columns_with_any_nan: {has_na}",
        f"- all_null_placeholder_columns: {all_na}",
        f"- constant_columns_or_flags: {constant_cols}",
        "",
        "## Recommended Uses",
        "",
        "Safe as the offline evaluation feature store for the corresponding zone. It is not a historical training matrix.",
        "",
    ]


def _known_limitations(path: Path, df: pd.DataFrame) -> str:
    name = path.name
    if name == "prices.parquet":
        return "Historical known-price curves are suitable for lag features; do not treat delivery timestamps after the as-of as legal unless available_at_utc proves availability."
    if name == "weather.parquet":
        return "Open-Meteo values are zone-weighted point forecasts, not measured generation or load."
    if name == "fuel_features.parquet":
        return "MIBGAS is a Spanish gas proxy; DE-LU use should be treated as a broad fuel-cost proxy."
    if "long_term" in name:
        return "Long-term context is not directly aligned to hourly evaluation targets without additional feature engineering."
    if name.startswith("feature_store_"):
        return "Feature stores are 24-row inference files, not training matrices."
    return "No additional limitation recorded."


def build_hidden_value_report(catalog: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        ("data_raw/eraa_2025/ERAA_2025_DemandData.zip", "eraa_2025", "future demand scenarios", "could improve long-term demand and residual-load priors", "long_term", "medium", "inventory members and selectively parse DE/ES country tables"),
        ("data_raw/eraa_2025/extracted/ERAA_2025_NTCs/", "eraa_2025", "interconnection NTC assumptions", "interconnection capacity can affect scarcity and price convergence", "long_term", "medium", "parse consolidated NTC xlsx files for DE/ES border-relevant rows"),
        ("data_raw/eraa_2025/extracted/ERAA_2025_HourlyENSData/", "eraa_2025", "adequacy/scarcity risk proxy", "hourly ENS scenarios can flag scarcity-prone periods/years", "long_term", "high", "aggregate ENS by country/year/scenario; avoid direct leakage into 2026 target"),
        ("data_raw/eraa_2025/ERAA_2025_PECDRES.zip", "eraa_2025", "renewable profile/weather-year scenarios", "could improve wind/solar proxy calibration in long-term module", "long_term", "high", "inventory-only for now; parse selected country metadata later"),
        ("data_raw/mibgas/manual/", "mibgas", "delivery product/point detail", "raw manual CSVs include product and PVB details beyond cleaned daily proxy", "eval", "low", "extend parser to preserve product curve features if needed"),
        ("data/long_term_ember.parquet", "ember", "generation mix and capacity", "renewable/fossil mix trends support scenario narrative and static context", "long_term", "low", "pivot by geography/year/category"),
        ("data/long_term_eurostat.parquet", "eurostat", "degree days and energy infrastructure", "nrg_chdd_m and infrastructure tables support demand/weather sensitivity context", "long_term", "medium", "select dataset-specific indicators and normalize by country"),
    ]
    rows = [
        {
            "file_path": path,
            "source": source,
            "likely_variable": variable,
            "why_useful": why,
            "eval_or_long_term": scope,
            "estimated_effort": effort,
            "recommended_action": action,
        }
        for path, source, variable, why, scope, effort, action in candidates
    ]
    df = pd.DataFrame(rows)
    df.to_csv(CATALOG_DIR / "hidden_value_candidates.csv", index=False)
    lines = ["# Hidden Value Candidates", "", df.to_markdown(index=False), ""]
    (CATALOG_DIR / "hidden_value_report.md").write_text("\n".join(lines), encoding="utf-8")
    return df


def update_source_manifest(catalog: pd.DataFrame, usability: pd.DataFrame) -> pd.DataFrame:
    clean_paths = [
        "data/prices.parquet",
        "data/weather.parquet",
        "data/fuel_features.parquet",
        "data/long_term_ember.parquet",
        "data/long_term_eurostat.parquet",
        "data/long_term_eraa_inputs.parquet",
        "data/long_term_scenario_inputs.parquet",
        "data/feature_store_de_lu.parquet",
        "data/feature_store_es.parquet",
    ]
    rows = []
    for rel_path in clean_paths:
        cat = catalog.loc[catalog["file_path"] == rel_path]
        if cat.empty:
            continue
        row = cat.iloc[0].to_dict()
        use = usability.loc[usability["file_path"] == rel_path]
        use_row = use.iloc[0].to_dict() if not use.empty else {}
        rows.append(
            {
                "clean_file": rel_path,
                "source": row["source"],
                "raw_source_files": _raw_source_hint(str(row["source"])),
                "row_count": row["row_count_estimate"],
                "date_range": f"{row.get('date_range_min', '')} to {row.get('date_range_max', '')}",
                "use": use_row.get("recommended_action", ""),
                "license_risk": row.get("license_risk", ""),
                "leakage_risk": row.get("leakage_risk", ""),
                "included_in_final_data_zip": True,
                "notes": use_row.get("reason", ""),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(METADATA_DIR / "source_manifest.csv", index=False)
    return manifest


def _raw_source_hint(source: str) -> str:
    mapping = {
        "entsoe": "data_raw/entsoe/",
        "open_meteo": "data_raw/open_meteo/",
        "mibgas": "data_raw/mibgas/manual/",
        "ember": "data_raw/ember/",
        "eurostat": "data_raw/eurostat/",
        "eraa_2025": "data_raw/eraa_2025/",
        "feature_store_de_lu": "data/prices.parquet;data/weather.parquet",
        "feature_store_es": "data/prices.parquet;data/weather.parquet",
    }
    return mapping.get(source, "")


def write_readme_data(catalog: pd.DataFrame, usability: pd.DataFrame, features: pd.DataFrame) -> None:
    core = catalog[catalog["file_path"].isin(_rel(path) for path in CORE_FILES)]
    lines = [
        "# Spikr Data Folder",
        "",
        "This folder is the offline-reproducible data surface for the Spikr notebook and model code. Final notebooks should read from `data/` only. API and manual acquisition outputs are frozen under `data_raw/` and documented under `data_raw_audit/`.",
        "",
        "## Files",
        "",
        core[["file_path", "source", "layer", "row_count_estimate", "date_range_min", "date_range_max", "source_decision"]].to_markdown(index=False) if not core.empty else "No core files found.",
        "",
        "## Source Stack",
        "",
        "- Short-term prices: `data/prices.parquet`, with ENTSO-E as primary official source and OMIE/Energy-Charts as cross-check/fallback rows.",
        "- Weather: `data/weather.parquet`, Open-Meteo weighted forecast features including the 2026-05-11 evaluation forecast snapshot.",
        "- Fuel proxy: `data/fuel_features.parquet`, parsed from manual MIBGAS CSVs with conservative `available_at_utc` timestamps.",
        "- Long-term context: `data/long_term_ember.parquet`, `data/long_term_eurostat.parquet`, and `data/long_term_scenario_inputs.parquet`.",
        "- Evaluation feature stores: `data/feature_store_de_lu.parquet` and `data/feature_store_es.parquet`, each exactly 24 hourly rows.",
        "",
        "## Exclusions",
        "",
        "- Electricity Maps remains private-benchmark only because of ML-training and redistribution risk; it is not included in final model matrices or clean data.",
        "- Large ERAA PECDWeather/PECDRES ZIPs are not fully extracted by default. ERAA is long-term/scenario context and currently inventory/manual-parse only.",
        "- Raw API snapshots in `data_raw/` are not notebook inputs; use cleaned `data/` files.",
        "",
        "## Offline Reproducibility",
        "",
        "The final notebook can run offline by reading the Parquet/CSV/JSON metadata in this folder. `available_at_utc` is the leakage-control column: rows are legal only when `available_at_utc <= AS_OF_UTC`, except that future-valid forecasts are allowed when their issue/fetch time is before the cutoff.",
        "",
        "## Catalog Artifacts",
        "",
        "- `data/metadata/dataset_catalog.csv`",
        "- `data/metadata/column_dictionary.csv`",
        "- `data/metadata/dataset_usability_matrix.csv`",
        "- `data/metadata/feature_opportunities.csv`",
        "",
        f"Feature opportunities currently list {len(features)} candidate features, including {int(features['include_in_mvp'].sum())} MVP candidates.",
        "",
    ]
    (DATA_DIR / "README_DATA.md").write_text("\n".join(lines), encoding="utf-8")


def update_project_readme() -> None:
    path = PROJECT_ROOT / "README.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    marker = "## Dataset Catalog"
    block = """## Dataset Catalog

The offline data folder is documented in `data/README_DATA.md`. Machine-readable data audit artifacts are:

- `data/metadata/dataset_catalog.csv`
- `data/metadata/column_dictionary.csv`
- `data/metadata/dataset_usability_matrix.csv`
- `data/metadata/feature_opportunities.csv`

Build and validate them with:

```bash
python -m src.scripts.14_build_dataset_catalog
python -m src.scripts.15_validate_dataset_catalog
```
"""
    if marker in text:
        text = text.split(marker, 1)[0].rstrip() + "\n\n" + block
    else:
        text = text.rstrip() + "\n\n" + block
    path.write_text(text + "\n", encoding="utf-8")


def run_catalog_build() -> dict[str, Any]:
    catalog, dictionary, inventory = build_catalog()
    usability = build_usability_matrix(catalog)
    features = build_feature_opportunities()
    write_core_profiles()
    hidden = build_hidden_value_report(catalog)
    source_manifest = update_source_manifest(catalog, usability)
    write_readme_data(catalog, usability, features)
    update_project_readme()
    summary = {
        "files_scanned": int(len(inventory)),
        "datasets_cataloged": int(len(catalog)),
        "column_dictionary_rows": int(len(dictionary)),
        "usability_rows": int(len(usability)),
        "feature_opportunities": int(len(features)),
        "hidden_value_candidates": int(len(hidden)),
        "clean_datasets": int((catalog["layer"] == "clean").sum()),
        "raw_or_manual_datasets": int(catalog["layer"].isin(["raw", "manual"]).sum()),
        "long_term_datasets": int((catalog["layer"] == "long_term").sum()),
        "private_benchmark_datasets": int((catalog["layer"] == "private_benchmark").sum()),
        "source_manifest_rows": int(len(source_manifest)),
    }
    write_json(METADATA_DIR / "dataset_catalog_summary.json", summary)
    return summary


def validate_catalog() -> dict[str, Any]:
    issues: list[str] = []
    required = [
        METADATA_DIR / "dataset_catalog.csv",
        METADATA_DIR / "column_dictionary.csv",
        METADATA_DIR / "dataset_usability_matrix.csv",
        METADATA_DIR / "feature_opportunities.csv",
    ]
    for path in required:
        if not path.exists():
            issues.append(f"missing {path}")
    if issues:
        raise AssertionError("; ".join(issues))
    catalog = pd.read_csv(METADATA_DIR / "dataset_catalog.csv")
    dictionary = pd.read_csv(METADATA_DIR / "column_dictionary.csv")
    usability = pd.read_csv(METADATA_DIR / "dataset_usability_matrix.csv")
    features = pd.read_csv(METADATA_DIR / "feature_opportunities.csv")
    if catalog.empty:
        issues.append("dataset_catalog.csv has no rows")
    if dictionary.empty:
        issues.append("column_dictionary.csv has no rows")
    if usability.empty:
        issues.append("dataset_usability_matrix.csv has no rows")
    if features.empty:
        issues.append("feature_opportunities.csv has no rows")
    for path in CORE_FILES:
        profile = PROFILE_DIR / f"{_dataset_id(path)}_profile.md"
        if not profile.exists():
            issues.append(f"missing core profile {profile}")
    def _assert_action(file_path: str, action: str, priority: str) -> None:
        rows = usability.loc[usability["file_path"] == file_path]
        if rows.empty:
            issues.append(f"{file_path} missing from usability matrix")
            return
        row = rows.iloc[0]
        if str(row["recommended_action"]) != action or str(row["priority"]) != priority:
            issues.append(f"{file_path} expected {action}/{priority}, got {row['recommended_action']}/{row['priority']}")
    _assert_action("data/prices.parquet", "use_now", "critical")
    _assert_action("data/weather.parquet", "use_now", "critical")
    em = catalog.loc[catalog["source"] == "electricity_maps"]
    if not em.empty and em["final_model_allowed"].astype(str).str.lower().isin(["true", "1"]).any():
        issues.append("Electricity Maps is marked final_model_allowed")
    de = pd.read_parquet(DATA_DIR / "feature_store_de_lu.parquet")
    es = pd.read_parquet(DATA_DIR / "feature_store_es.parquet")
    if list(de.columns) != list(es.columns):
        issues.append("feature_store_de_lu and feature_store_es columns differ")
    for path in CORE_FILES:
        if not path.exists():
            continue
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        for col in [c for c in df.columns if "timestamp" in c.lower() or c == "available_at_utc"]:
            parsed = pd.to_datetime(df[col], utc=True, errors="coerce")
            if parsed.notna().any():
                if parsed.min() < pd.Timestamp("1990-01-01T00:00:00Z") or parsed.max() > pd.Timestamp("2040-01-01T00:00:00Z"):
                    issues.append(f"{path} has impossible timestamp range in {col}")
        rows = usability.loc[usability["file_path"] == _rel(path)]
        if not rows.empty and bool(rows.iloc[0].get("usable_for_eval_inference", False)) and "available_at_utc" in df.columns:
            available = pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce")
            if (available > AS_OF_UTC).any():
                issues.append(f"{path} eval inference rows have available_at_utc after AS_OF_UTC")
    if issues:
        CATALOG_DIR.mkdir(parents=True, exist_ok=True)
        (CATALOG_DIR / "catalog_issues.md").write_text("# Dataset Catalog Validation Issues\n\n" + "\n".join(f"- {x}" for x in issues) + "\n", encoding="utf-8")
        raise AssertionError("; ".join(issues))
    result = {
        "dataset_catalog_rows": int(len(catalog)),
        "column_dictionary_rows": int(len(dictionary)),
        "usability_rows": int(len(usability)),
        "feature_opportunity_rows": int(len(features)),
        "validated_at_utc": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
        "ok": True,
    }
    write_json(METADATA_DIR / "dataset_catalog_validation_report.json", result)
    return result
