from __future__ import annotations

import argparse
import json
import os
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.audit.audit_utils import write_yaml
from src.config import DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, METADATA_DIR
from src.io_utils import ensure_dirs, load_env, utc_now, write_json, write_parquet_or_csv

BASE_URL = "https://api.ember-energy.org"

SCHEMA_URLS = [
    f"{BASE_URL}/openapi.json",
    f"{BASE_URL}/docs",
    f"{BASE_URL}/redoc",
    f"{BASE_URL}/-/metadata",
    f"{BASE_URL}/v1/openapi.json",
    f"{BASE_URL}/v1/docs",
    f"{BASE_URL}/v1/redoc",
]

CANDIDATE_ENDPOINTS = [
    "/",
    "/docs",
    "/openapi.json",
    "/generation_annual.json",
    "/capacity_annual.json",
    "/intensity_annual.json",
    "/generation_monthly.json",
    "/emissions_annual.json",
    "/demand_annual.json",
    "/tables",
    "/-/metadata",
    "/api",
    "/datasets",
    "/v1/carbon-intensity/yearly",
    "/v1/carbon-intensity/monthly",
    "/v1/electricity-demand/yearly",
    "/v1/electricity-demand/monthly",
    "/v1/power-sector-emissions/yearly",
    "/v1/power-sector-emissions/monthly",
    "/v1/electricity-generation/yearly",
    "/v1/electricity-generation/monthly",
    "/v1/installed-capacity/monthly",
]

COUNTRY_VALUES = ["Germany", "Spain", "DE", "ES"]

NORMALIZED_COLUMNS = [
    "geography",
    "country_code",
    "year",
    "month",
    "variable",
    "category",
    "value",
    "unit",
    "source",
    "available_at_utc",
]


def _stamp(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def _redact(value: Any) -> Any:
    token = os.getenv("EMBER_API_KEY")
    if isinstance(value, str):
        return value.replace(token, "<redacted>") if token else value
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if str(key).lower() in {"authorization", "x-api-key", "api-key", "apikey", "api_key", "key"}:
                out[key] = "<redacted>"
            else:
                out[key] = _redact(item)
        return out
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _auth_methods(api_key: str | None) -> list[dict[str, Any]]:
    methods = [{"name": "no_auth", "headers": {}, "params": {}}]
    if not api_key:
        return methods
    methods.extend(
        [
            {"name": "authorization_bearer", "headers": {"Authorization": f"Bearer {api_key}"}, "params": {}},
            {"name": "x-api-key", "headers": {"x-api-key": api_key}, "params": {}},
            {"name": "X-API-Key", "headers": {"X-API-Key": api_key}, "params": {}},
            {"name": "api-key", "headers": {"api-key": api_key}, "params": {}},
            {"name": "apikey_header", "headers": {"apikey": api_key}, "params": {}},
            {"name": "api_key_query", "headers": {}, "params": {"api_key": api_key}},
            {"name": "key_query", "headers": {}, "params": {"key": api_key}},
            {"name": "apikey_query", "headers": {}, "params": {"apikey": api_key}},
        ]
    )
    return methods


def _request(
    session: requests.Session,
    url: str,
    auth_method: dict[str, Any],
    params: dict[str, Any] | None = None,
    timeout: int = 30,
) -> tuple[requests.Response | None, dict[str, Any]]:
    merged_params = {**auth_method.get("params", {}), **(params or {})}
    try:
        response = session.get(url, headers=auth_method.get("headers", {}), params=merged_params, timeout=timeout)
        content_type = response.headers.get("content-type", "")
        text = response.text[:300]
        parsed_json_keys = ""
        if "json" in content_type.lower() or response.text.strip().startswith(("{", "[")):
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    parsed_json_keys = ",".join(map(str, list(payload.keys())[:30]))
                elif isinstance(payload, list):
                    parsed_json_keys = f"list[{len(payload)}]"
            except Exception:
                parsed_json_keys = ""
        row = {
            "url": url,
            "method": "GET",
            "auth_method_name": auth_method["name"],
            "status_code": response.status_code,
            "content_type": content_type,
            "response_bytes": len(response.content),
            "first_300_chars": _redact(text),
            "parsed_json_keys": parsed_json_keys,
            "success": response.status_code < 400,
            "params_json": json.dumps(_redact(merged_params), sort_keys=True),
        }
        return response, row
    except Exception as exc:
        return None, {
            "url": url,
            "method": "GET",
            "auth_method_name": auth_method["name"],
            "status_code": None,
            "content_type": "",
            "response_bytes": 0,
            "first_300_chars": "",
            "parsed_json_keys": "",
            "success": False,
            "params_json": json.dumps(_redact(merged_params), sort_keys=True),
            "error": repr(exc),
        }


def _extract_openapi(payload: Any) -> tuple[list[str], dict[str, Any]]:
    if not isinstance(payload, dict) or "paths" not in payload:
        return [], {}
    paths = sorted(map(str, payload.get("paths", {}).keys()))
    components = payload.get("components") or {}
    security_schemes = components.get("securitySchemes") or payload.get("securitySchemes") or {}
    return paths, security_schemes


def discover_ember_api(fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    ensure_dirs()
    load_env()
    fetched_at_utc = fetched_at_utc or utc_now()
    session = requests.Session()
    discovered_paths: list[str] = []
    security_schemes: dict[str, Any] = {}
    attempts: list[dict[str, Any]] = []
    openapi_path: str | None = None
    no_auth = {"name": "no_auth", "headers": {}, "params": {}}
    for url in SCHEMA_URLS:
        response, row = _request(session, url, no_auth, timeout=30)
        attempts.append(row)
        if response is None or response.status_code >= 400:
            continue
        try:
            payload = response.json()
        except Exception:
            continue
        paths, schemes = _extract_openapi(payload)
        if "paths" in payload:
            openapi_path = str(DATA_RAW_DIR / "ember" / "openapi_discovered.json")
            write_json(Path(openapi_path), payload)
            discovered_paths = paths
            security_schemes = schemes
            if paths:
                break
    paths_path = DATA_RAW_AUDIT_DIR / "ember" / "openapi_paths.csv"
    paths_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": discovered_paths}).to_csv(paths_path, index=False)
    return {
        "openapi_found": bool(discovered_paths),
        "openapi_path": openapi_path,
        "paths": discovered_paths,
        "security_schemes": security_schemes,
        "schema_attempts": attempts,
        "openapi_paths_csv": str(paths_path),
    }


def _frame_from_json(payload: Any) -> pd.DataFrame:
    if isinstance(payload, list):
        return pd.json_normalize(payload)
    if not isinstance(payload, dict):
        return pd.DataFrame()
    for key in ("data", "results", "rows"):
        value = payload.get(key)
        if isinstance(value, list):
            if key == "rows" and isinstance(payload.get("columns"), list):
                columns = [col.get("name", col) if isinstance(col, dict) else col for col in payload["columns"]]
                return pd.DataFrame(value, columns=columns if value and not isinstance(value[0], dict) else None)
            return pd.json_normalize(value)
    for value in payload.values():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return pd.json_normalize(value)
    return pd.json_normalize(payload)


def _response_to_frame(response: requests.Response) -> pd.DataFrame:
    text = response.text.strip()
    content_type = response.headers.get("content-type", "").lower()
    if "json" in content_type or text.startswith(("{", "[")):
        try:
            return _frame_from_json(response.json())
        except Exception:
            return pd.DataFrame()
    if "," in text[:500] or "\t" in text[:500]:
        try:
            return pd.read_csv(StringIO(response.text))
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _first_existing(columns: list[str], candidates: list[str]) -> str | None:
    lower = {str(col).lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _variable_from_endpoint(endpoint: str) -> str:
    name = endpoint.strip("/").replace(".json", "")
    for token in ("generation", "capacity", "intensity", "emissions", "demand"):
        if token in name:
            return token
    return name or "unknown"


def _normalize_ember_frame(frame: pd.DataFrame, endpoint: str, fetched_at_utc: pd.Timestamp) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)
    work = frame.copy()
    columns = list(work.columns)
    geo_col = _first_existing(columns, ["geography", "country", "country_name", "area", "entity", "location"])
    code_col = _first_existing(columns, ["country_code", "iso_code", "code", "area_code"])
    year_col = _first_existing(columns, ["year"])
    month_col = _first_existing(columns, ["month"])
    date_col = _first_existing(columns, ["date", "datetime", "time"])
    variable_col = _first_existing(columns, ["variable", "metric", "series"])
    category_col = _first_existing(columns, ["category", "fuel", "technology", "source", "series", "type"])
    value_col = _first_existing(columns, ["value", "generation", "generation_twh", "demand_twh", "emissions_mtco2", "capacity_gw", "carbon_intensity_gco2_kwh", "intensity"])
    unit_col = _first_existing(columns, ["unit", "units"])

    if geo_col:
        geo_text = work[geo_col].astype(str)
        work = work.loc[geo_text.isin(COUNTRY_VALUES) | geo_text.str.contains("Germany|Spain", case=False, na=False)].copy()
    elif code_col:
        code_text = work[code_col].astype(str)
        work = work.loc[code_text.isin(["DE", "ES"])].copy()
    if work.empty:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)

    if year_col is None and date_col:
        parsed_date = pd.to_datetime(work[date_col], errors="coerce")
        work["_year"] = parsed_date.dt.year
        work["_month"] = parsed_date.dt.month
        year_col = "_year"
        month_col = month_col or "_month"

    id_cols = {col for col in [geo_col, code_col, year_col, month_col, date_col, variable_col, category_col, unit_col] if col}
    if value_col:
        value_sources = [value_col]
    else:
        value_sources = [
            col
            for col in work.columns
            if col not in id_cols
            and not str(col).lower().startswith("is_")
            and pd.api.types.is_numeric_dtype(pd.to_numeric(work[col], errors="coerce"))
        ]
    rows = []
    endpoint_variable = _variable_from_endpoint(endpoint)
    for item in work.to_dict(orient="records"):
        for value_source in value_sources:
            value = pd.to_numeric(item.get(value_source), errors="coerce")
            if pd.isna(value):
                continue
            rows.append(
                {
                    "geography": item.get(geo_col, "") if geo_col else "",
                    "country_code": item.get(code_col, "") if code_col else "",
                    "year": item.get(year_col, pd.NA) if year_col else pd.NA,
                    "month": item.get(month_col, pd.NA) if month_col else pd.NA,
                    "variable": item.get(variable_col, endpoint_variable) if variable_col else endpoint_variable,
                    "category": item.get(category_col, value_source) if category_col else value_source,
                    "value": float(value),
                    "unit": item.get(unit_col, "") if unit_col else _unit_from_value_column(value_source),
                    "source": "ember",
                    "available_at_utc": fetched_at_utc,
                }
            )
    out = pd.DataFrame(rows, columns=NORMALIZED_COLUMNS)
    return out


def _candidate_data_endpoints(discovered_paths: list[str]) -> list[str]:
    data_like = []
    for path in discovered_paths:
        lower = path.lower()
        if any(word in lower for word in ("generation", "capacity", "intensity", "emissions", "demand")):
            if not path.startswith("/v1/"):
                data_like.append(f"/v1{path}")
            else:
                data_like.append(path)
    if data_like:
        merged = data_like
    else:
        merged = CANDIDATE_ENDPOINTS
    seen = set()
    out = []
    for endpoint in merged:
        endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        if endpoint not in seen:
            seen.add(endpoint)
            out.append(endpoint)
    return out


def _unit_from_value_column(column: str) -> str:
    lower = str(column).lower()
    if "twh" in lower:
        return "TWh"
    if "pct" in lower or "percent" in lower:
        return "percent"
    if "mtco2" in lower:
        return "MtCO2"
    if "gco2" in lower:
        return "gCO2/kWh"
    if "gw" in lower:
        return "GW"
    return ""


def _sample_params_for_endpoint(endpoint: str) -> list[dict[str, Any]]:
    lower = endpoint.lower()
    if not any(word in lower for word in ("generation", "capacity", "intensity", "emissions", "demand")):
        return [{}]
    if "monthly" in lower:
        dates = {"start_date": "2023-01", "end_date": "2024-12"}
    else:
        dates = {"start_date": "2023", "end_date": "2024"}
    return [
        {"entity": "Germany", **dates},
        {"entity": "Spain", **dates},
        {"entity_code": "DEU", **dates},
        {"entity_code": "ESP", **dates},
        {"entity_code": "DE", **dates},
        {"entity_code": "ES", **dates},
    ]


def _write_reports(df: pd.DataFrame) -> dict[str, str]:
    audit_dir = DATA_RAW_AUDIT_DIR / "ember"
    audit_dir.mkdir(parents=True, exist_ok=True)
    schema_path = audit_dir / "schema_report.md"
    lines = ["# Schema report: ember", "", f"- rows: {len(df)}", f"- columns: {len(df.columns)}", "", "| column | dtype | non_null |", "|---|---:|---:|"]
    for col in df.columns:
        lines.append(f"| {col} | {df[col].dtype} | {int(df[col].notna().sum())} |")
    schema_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    coverage_path = audit_dir / "coverage_report.csv"
    coverage_rows = []
    if not df.empty:
        for geo, group in df.groupby("geography", dropna=False):
            coverage_rows.append(
                {
                    "source": "ember",
                    "geography": geo,
                    "rows": int(len(group)),
                    "min_year": group["year"].min() if "year" in group else "",
                    "max_year": group["year"].max() if "year" in group else "",
                    "variables": ",".join(sorted(set(map(str, group["variable"].dropna())))) if "variable" in group else "",
                }
            )
    pd.DataFrame(coverage_rows, columns=["source", "geography", "rows", "min_year", "max_year", "variables"]).to_csv(coverage_path, index=False)
    missing_path = audit_dir / "missingness_report.csv"
    missing = pd.DataFrame(
        {
            "column": list(df.columns),
            "missing_count": [int(df[col].isna().sum()) for col in df.columns],
            "missing_fraction": [float(df[col].isna().mean()) if len(df) else 0.0 for col in df.columns],
        }
    )
    missing.to_csv(missing_path, index=False)
    return {"schema_report": str(schema_path), "coverage_report": str(coverage_path), "missingness_report": str(missing_path)}


def _write_manual_instructions(reason: str) -> Path:
    path = DATA_RAW_AUDIT_DIR / "ember" / "manual_download_needed.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Ember manual download needed\n\n"
        f"Automated API access did not produce a normalized data sample: {reason}\n\n"
        "Manual fallback: download Ember Yearly Electricity Data and Monthly Electricity Data CSV files from the official Ember website. "
        "Save the frozen CSV files under `data_raw/ember/manual/` and keep a note with source URL, download UTC time, and license/terms page under `data_raw/manual_downloads/source_terms/`.\n",
        encoding="utf-8",
    )
    return path


def audit_ember_api(fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    ensure_dirs()
    load_env()
    fetched_at_utc = fetched_at_utc or utc_now()
    api_key = os.getenv("EMBER_API_KEY")
    discovery = discover_ember_api(fetched_at_utc)
    session = requests.Session()
    auth_methods = _auth_methods(api_key)
    endpoints = _candidate_data_endpoints(discovery["paths"])
    matrix_rows: list[dict[str, Any]] = []
    normalized_frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    working_auth = ""
    working_endpoint = ""

    for endpoint in endpoints:
        url = f"{BASE_URL}{endpoint}"
        endpoint_worked = False
        if working_auth:
            auth_sequence = [method for method in auth_methods if method["name"] == working_auth]
        else:
            auth_sequence = auth_methods
        target_samples = 2 if any(word in endpoint.lower() for word in ("generation", "capacity", "intensity", "emissions", "demand")) else 1
        samples_for_endpoint = 0
        for auth_method in auth_sequence:
            for sample_params in _sample_params_for_endpoint(endpoint):
                response, row = _request(session, url, auth_method, params=sample_params, timeout=45)
                matrix_rows.append(row)
                if response is None or response.status_code >= 400:
                    continue
                frame = _response_to_frame(response)
                normalized = _normalize_ember_frame(frame, endpoint, fetched_at_utc)
                if normalized.empty:
                    continue
                raw_path = DATA_RAW_DIR / "ember" / f"{_safe_name(endpoint.strip('/') or 'root')}_{auth_method['name']}_{len(manifest_rows)+1}__fetched_{_stamp(fetched_at_utc)}.json"
                try:
                    payload = response.json()
                    write_json(raw_path, payload)
                except Exception:
                    raw_path = raw_path.with_suffix(".txt")
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(_redact(response.text), encoding="utf-8")
                normalized_frames.append(normalized)
                manifest_rows.append(
                    {
                        "endpoint": endpoint,
                        "auth_method_used": auth_method["name"],
                        "sample_params_json": json.dumps(_redact(sample_params), sort_keys=True),
                        "raw_snapshot_path": str(raw_path),
                        "rows_normalized": int(len(normalized)),
                        "fetched_at_utc": fetched_at_utc.isoformat(),
                    }
                )
                working_auth = working_auth or auth_method["name"]
                working_endpoint = working_endpoint or endpoint
                endpoint_worked = True
                samples_for_endpoint += 1
                if samples_for_endpoint >= target_samples:
                    break
            if endpoint_worked:
                break

    matrix = pd.DataFrame(matrix_rows)
    matrix_path = DATA_RAW_AUDIT_DIR / "ember" / "auth_endpoint_matrix.csv"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(matrix_path, index=False)

    normalized_all = pd.concat(normalized_frames, ignore_index=True) if normalized_frames else pd.DataFrame(columns=NORMALIZED_COLUMNS)
    if not normalized_all.empty:
        normalized_all = normalized_all.drop_duplicates().reset_index(drop=True)
        data_path = write_parquet_or_csv(normalized_all, DATA_DIR / "long_term_ember.parquet")
        manifest_path = METADATA_DIR / "ember_source_manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
        decision = "USE_LATER_LONG_TERM"
        reason = f"Ember API normalized {len(normalized_all)} rows using {working_auth} on {working_endpoint}."
    else:
        data_path = None
        manifest_path = None
        status_counts = matrix["status_code"].fillna("ERR").astype(str).value_counts().to_dict() if not matrix.empty else {}
        reason = f"API key {'present' if api_key else 'missing'} but no tested endpoint produced normalized Germany/Spain long-term data; status counts={status_counts}"
        decision = "SKIP"
        _write_manual_instructions(reason)

    reports = _write_reports(normalized_all)
    access = {
        "source": "ember",
        "ok": not normalized_all.empty,
        "credential_status": "present" if api_key else "missing",
        "openapi_found": discovery["openapi_found"],
        "openapi_path": discovery["openapi_path"],
        "openapi_paths_csv": discovery["openapi_paths_csv"],
        "auth_endpoint_matrix": str(matrix_path),
        "auth_method_used": working_auth,
        "endpoint_used": working_endpoint,
        "rows_sampled": int(len(normalized_all)),
        "decision": decision,
        "reason": reason,
        "data_path": str(data_path) if data_path else None,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "fetched_at_utc": fetched_at_utc.isoformat(),
    }
    write_json(DATA_RAW_AUDIT_DIR / "ember" / "access_test.json", access)
    card = {
        "source": "ember",
        "default_decision": decision,
        "final_model_allowed": True,
        "use_for_eval_model": False,
        "use_for_long_term": not normalized_all.empty,
        "credential_env": "EMBER_API_KEY",
        "auth_method_used": working_auth,
        "endpoint_used": working_endpoint,
        "license_risk": "medium",
        "reports": reports,
        "reason": reason,
    }
    write_yaml(DATA_RAW_AUDIT_DIR / "source_cards" / "ember.yaml", card)
    return {"parsed": normalized_all, "access": access, "reports": reports, "source_card": card}


def fetch_ember() -> dict[str, Any]:
    return audit_ember_api()


def _main() -> None:
    argparse.ArgumentParser(description="Discover and audit Ember API access.").parse_args()
    result = audit_ember_api()
    printable = {key: value for key, value in result.items() if key != "parsed"}
    print(printable)


if __name__ == "__main__":
    _main()
