from __future__ import annotations

import calendar
import importlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from io import StringIO
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yaml

from src.audit.audit_utils import write_yaml
from src.config import (
    AS_OF_UTC,
    DATA_DIR,
    DATA_RAW_AUDIT_DIR,
    DATA_RAW_DIR,
    EVAL_END_UTC,
    EVAL_START_UTC,
    LOCAL_TZ,
    METADATA_DIR,
    WEATHER_POINTS,
)
from src.data_fetch.fetch_ember import audit_ember_api
from src.data_fetch.fetch_entsoe import audit_entsoe_prices, download_entsoe_selected, fetch_entsoe_range
from src.io_utils import ensure_dirs, env_flag, load_env, save_raw_snapshot, utc_now, write_json, write_parquet_or_csv
from src.preprocessing.aggregate_mtu import aggregate_15min_prices_to_hourly

ENTSOE_BASE_URL = "https://web-api.tp.entsoe.eu/api"
ENERGY_CHARTS_BASE_URL = "https://api.energy-charts.info"
OPEN_METEO_LIVE_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ECMWF_URL = "https://api.open-meteo.com/v1/ecmwf"
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
ELECTRICITY_MAPS_BASE_URL = "https://api.electricitymap.org"
EUROSTAT_BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

BERLIN_TZ = ZoneInfo(LOCAL_TZ)
MADRID_TZ = ZoneInfo("Europe/Madrid")

ENTSOE_ZONE_EICS = {
    "DE-LU": "10Y1001A1001A82H",
    "ES": "10YES-REE------0",
}

OPEN_METEO_VARIABLES = [
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]

DECISION_COLUMNS = [
    "source",
    "access_test_status",
    "credential_status",
    "method_used",
    "endpoint_used",
    "auth_method_used",
    "zones_de_lu_available",
    "zones_es_available",
    "variables_available",
    "historical_coverage_start",
    "historical_coverage_end",
    "forecast_available",
    "time_resolution",
    "has_available_at_utc",
    "final_model_allowed",
    "license_risk",
    "leakage_risk",
    "implementation_difficulty",
    "use_for_eval_model",
    "use_for_long_term",
    "rows_sampled",
    "decision",
    "reason",
    "next_action",
]


@dataclass
class SourceOutcome:
    source: str
    decision_row: dict[str, Any]
    parsed: pd.DataFrame = field(default_factory=pd.DataFrame)
    access: dict[str, Any] = field(default_factory=dict)
    manual_items: list[dict[str, str]] = field(default_factory=list)
    source_card: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineContext:
    mode: str
    start_date: str
    end_date: str
    as_of_utc: pd.Timestamp
    max_test_days: int
    allow_electricity_maps_final: bool
    fetched_at_utc: pd.Timestamp = field(default_factory=utc_now)
    request_log: list[dict[str, Any]] = field(default_factory=list)
    outcomes: list[SourceOutcome] = field(default_factory=list)


def _stamp(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        out = value
        for env_name in ("EMBER_API_KEY", "ENTSOE_API_KEY", "ELECTRICITY_MAPS_TOKEN", "ESIOS_TOKEN"):
            secret = os.getenv(env_name)
            if secret:
                out = out.replace(secret, "<redacted>")
        return out
    if isinstance(value, dict):
        redacted: dict[Any, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(word in lowered for word in ("token", "api_key", "apikey", "authorization", "auth-token")):
                redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _json_dumps(value: Any) -> str:
    return json.dumps(_redact(value), sort_keys=True, default=str)


def _to_utc(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def _parse_date(value: str) -> date:
    return pd.Timestamp(value).date()


def _period_param(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y%m%d%H%M")


def _month_chunks(start_date: str, end_date: str) -> Iterable[tuple[str, str]]:
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        last_day = calendar.monthrange(cursor.year, cursor.month)[1]
        chunk_start = max(start, cursor)
        chunk_end = min(end, date(cursor.year, cursor.month, last_day))
        yield chunk_start.isoformat(), chunk_end.isoformat()
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)


def _request_get(
    ctx: PipelineContext,
    session: requests.Session,
    source: str,
    endpoint_name: str,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 45,
) -> requests.Response | None:
    started = time.monotonic()
    params = params or {}
    try:
        response = session.get(url, params=params, headers=headers, timeout=timeout)
        ctx.request_log.append(
            {
                "source": source,
                "endpoint_name": endpoint_name,
                "url": url,
                "params_json": _json_dumps(params),
                "status_code": response.status_code,
                "ok": response.status_code < 400,
                "bytes": len(response.content),
                "content_type": response.headers.get("content-type"),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "error": "",
            }
        )
        return response
    except Exception as exc:
        ctx.request_log.append(
            {
                "source": source,
                "endpoint_name": endpoint_name,
                "url": url,
                "params_json": _json_dumps(params),
                "status_code": None,
                "ok": False,
                "bytes": 0,
                "content_type": None,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "error": repr(exc),
            }
        )
        return None


def _save_text_snapshot(source: str, dataset: str, text: str, fetched_at_utc: pd.Timestamp, suffix: str = ".txt", subdir: str | None = None) -> Path:
    root = DATA_RAW_DIR / _safe_name(source)
    if subdir:
        root = root / subdir
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{_safe_name(dataset)}__fetched_{_stamp(fetched_at_utc)}{suffix}"
    path.write_text(_redact(text), encoding="utf-8")
    return path


def _save_json_snapshot(source: str, dataset: str, payload: Any, fetched_at_utc: pd.Timestamp, subdir: str | None = None) -> Path:
    if not subdir:
        return save_raw_snapshot(payload, source, dataset, fetched_at_utc)
    root = DATA_RAW_DIR / _safe_name(source) / subdir
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{_safe_name(dataset)}__fetched_{_stamp(fetched_at_utc)}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(_redact(payload), f, ensure_ascii=False, indent=2, default=str)
    return path


def _write_reports(source: str, df: pd.DataFrame, notes: str = "") -> dict[str, str]:
    audit_dir = DATA_RAW_AUDIT_DIR / source
    audit_dir.mkdir(parents=True, exist_ok=True)
    schema_lines = [f"# Schema report: {source}", ""]
    if notes:
        schema_lines.extend([notes, ""])
    schema_lines.extend(
        [
            f"- rows: {len(df)}",
            f"- columns: {len(df.columns)}",
            "",
            "| column | dtype | non_null |",
            "|---|---:|---:|",
        ]
    )
    for col in df.columns:
        schema_lines.append(f"| {col} | {df[col].dtype} | {int(df[col].notna().sum())} |")
    schema_path = audit_dir / "schema_report.md"
    schema_path.write_text("\n".join(schema_lines) + "\n", encoding="utf-8")

    coverage_rows: list[dict[str, Any]] = []
    if not df.empty:
        work = df.copy()
        for col in ("timestamp_utc", "available_at_utc", "date"):
            if col in work.columns:
                parsed = pd.to_datetime(work[col], utc=True, errors="coerce")
                if "zone" in work.columns:
                    for zone, group in work.assign(_parsed=parsed).groupby("zone", dropna=False):
                        coverage_rows.append(
                            {
                                "source": source,
                                "zone": zone,
                                "column": col,
                                "rows": int(len(group)),
                                "parsed_non_null": int(group["_parsed"].notna().sum()),
                                "min_utc": group["_parsed"].min().isoformat() if group["_parsed"].notna().any() else "",
                                "max_utc": group["_parsed"].max().isoformat() if group["_parsed"].notna().any() else "",
                            }
                        )
                else:
                    coverage_rows.append(
                        {
                            "source": source,
                            "zone": "",
                            "column": col,
                            "rows": int(len(work)),
                            "parsed_non_null": int(parsed.notna().sum()),
                            "min_utc": parsed.min().isoformat() if parsed.notna().any() else "",
                            "max_utc": parsed.max().isoformat() if parsed.notna().any() else "",
                        }
                    )
    coverage_path = audit_dir / "coverage_report.csv"
    pd.DataFrame(coverage_rows, columns=["source", "zone", "column", "rows", "parsed_non_null", "min_utc", "max_utc"]).to_csv(coverage_path, index=False)

    missing = pd.DataFrame(
        {
            "column": list(df.columns),
            "missing_count": [int(df[col].isna().sum()) for col in df.columns],
            "missing_fraction": [float(df[col].isna().mean()) if len(df) else 0.0 for col in df.columns],
        }
    )
    missing_path = audit_dir / "missingness_report.csv"
    missing.to_csv(missing_path, index=False)
    return {"schema_report": str(schema_path), "coverage_report": str(coverage_path), "missingness_report": str(missing_path)}


def _write_source_card(source: str, card: dict[str, Any]) -> Path:
    card_dir = DATA_RAW_AUDIT_DIR / "source_cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    return write_yaml(card_dir / f"{source}.yaml", _redact(card))


def _base_decision(source: str) -> dict[str, Any]:
    return {col: "" for col in DECISION_COLUMNS} | {
        "source": source,
        "access_test_status": "not_run",
        "credential_status": "not_required",
        "zones_de_lu_available": False,
        "zones_es_available": False,
        "variables_available": "",
        "historical_coverage_start": "",
        "historical_coverage_end": "",
        "forecast_available": False,
        "time_resolution": "",
        "has_available_at_utc": False,
        "final_model_allowed": True,
        "license_risk": "medium",
        "leakage_risk": "medium",
        "implementation_difficulty": "medium",
        "use_for_eval_model": False,
        "use_for_long_term": False,
        "decision": "SKIP",
        "reason": "",
        "next_action": "",
    }


def _availability_for_day_ahead(timestamp_utc: Any, tz: ZoneInfo = BERLIN_TZ) -> pd.Timestamp:
    ts = pd.Timestamp(timestamp_utc).tz_convert("UTC")
    local_delivery_date = ts.tz_convert(tz).date()
    publication_local = datetime(local_delivery_date.year, local_delivery_date.month, local_delivery_date.day, 12, 30, tzinfo=tz) - pd.Timedelta(days=1)
    return pd.Timestamp(publication_local).tz_convert("UTC")


def _iso_duration_to_timedelta(value: str) -> pd.Timedelta:
    match = re.fullmatch(r"P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?)?", value or "")
    if not match:
        return pd.Timedelta(hours=1)
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    return pd.Timedelta(days=days, hours=hours, minutes=minutes)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str | None:
    for child in element.iter():
        if _strip_ns(child.tag) == name:
            return child.text
    return None


def parse_entsoe_price_xml(xml_text: str, zone: str, fetched_at_utc: pd.Timestamp) -> pd.DataFrame:
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except Exception:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for time_series in [el for el in root.iter() if _strip_ns(el.tag) == "TimeSeries"]:
        periods = [el for el in time_series if _strip_ns(el.tag) == "Period"]
        for period in periods:
            start_text = None
            resolution = "PT60M"
            for child in period:
                name = _strip_ns(child.tag)
                if name == "timeInterval":
                    start_text = _child_text(child, "start")
                elif name == "resolution":
                    resolution = child.text or "PT60M"
            if not start_text:
                continue
            start = pd.Timestamp(start_text).tz_convert("UTC")
            step = _iso_duration_to_timedelta(resolution)
            for point in [el for el in period if _strip_ns(el.tag) == "Point"]:
                position_text = _child_text(point, "position")
                price_text = _child_text(point, "price.amount")
                if position_text is None or price_text is None:
                    continue
                timestamp = start + (int(position_text) - 1) * step
                rows.append(
                    {
                        "zone": zone,
                        "timestamp_utc": timestamp,
                        "price_eur_mwh": pd.to_numeric(price_text, errors="coerce"),
                        "source": "entsoe",
                        "fetched_at_utc": fetched_at_utc,
                        "available_at_utc": _availability_for_day_ahead(timestamp, BERLIN_TZ),
                        "resolution_original": resolution,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.dropna(subset=["timestamp_utc", "price_eur_mwh"])
    if out.empty:
        return out
    diffs = out.sort_values("timestamp_utc").groupby("zone")["timestamp_utc"].diff().dropna()
    if not diffs.empty and diffs.min() <= pd.Timedelta(minutes=15):
        hourly = aggregate_15min_prices_to_hourly(out, "timestamp_utc", "price_eur_mwh")
        meta = out.groupby(["zone", out["timestamp_utc"].dt.floor("h")], as_index=False).agg(
            available_at_utc=("available_at_utc", "max"),
            fetched_at_utc=("fetched_at_utc", "max"),
            resolution_original=("resolution_original", lambda x: ",".join(sorted(set(map(str, x))))),
        )
        meta = meta.rename(columns={"timestamp_utc": "hour_utc"})
        hourly = hourly.rename(columns={"timestamp_utc": "hour_utc"}).merge(meta, on=["zone", "hour_utc"], how="left")
        hourly = hourly.rename(columns={"hour_utc": "timestamp_utc"})
        hourly["source"] = "entsoe"
        return hourly[
            [
                "zone",
                "timestamp_utc",
                "price_eur_mwh",
                "source",
                "fetched_at_utc",
                "available_at_utc",
                "resolution_original",
                "aggregated_from_15min_flag",
            ]
        ]
    out["aggregated_from_15min_flag"] = False
    return out[
        [
            "zone",
            "timestamp_utc",
            "price_eur_mwh",
            "source",
            "fetched_at_utc",
            "available_at_utc",
            "resolution_original",
            "aggregated_from_15min_flag",
        ]
    ]


def _fetch_entsoe_prices_for_range(
    ctx: PipelineContext,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    dataset_prefix: str,
    mirror_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    token = os.getenv("ENTSOE_API_KEY")
    if not token:
        return pd.DataFrame(), [{"ok": False, "error": "ENTSOE_API_KEY not set"}]
    session = requests.Session()
    frames: list[pd.DataFrame] = []
    attempts: list[dict[str, Any]] = []
    for zone, eic in ENTSOE_ZONE_EICS.items():
        base_params = {
            "securityToken": token,
            "documentType": "A44",
            "in_Domain": eic,
            "out_Domain": eic,
            "periodStart": _period_param(start_utc),
            "periodEnd": _period_param(end_utc),
        }
        for label, params in (
            ("day_ahead_prices_process_A01", {**base_params, "processType": "A01"}),
            ("day_ahead_prices_no_process", base_params),
        ):
            response = _request_get(ctx, session, "entsoe", label, ENTSOE_BASE_URL, params=params, timeout=60)
            safe_params = {k: ("<redacted>" if k == "securityToken" else v) for k, v in params.items()}
            attempt: dict[str, Any] = {"zone": zone, "params": safe_params, "attempt": label, "ok": False}
            if response is None:
                attempt["error"] = "request exception"
                attempts.append(attempt)
                continue
            attempt.update({"status_code": response.status_code, "bytes": len(response.content), "text_sample": response.text[:500] if response.status_code >= 400 else ""})
            if response.status_code < 400:
                raw_path = _save_text_snapshot("entsoe", f"{dataset_prefix}_{zone}_{label}", response.text, ctx.fetched_at_utc, suffix=".xml")
                attempt["raw_snapshot_path"] = str(raw_path)
                if mirror_dir is not None:
                    mirror = mirror_dir / "entsoe"
                    mirror.mkdir(parents=True, exist_ok=True)
                    (mirror / raw_path.name).write_text(_redact(response.text), encoding="utf-8")
                parsed = parse_entsoe_price_xml(response.text, zone, ctx.fetched_at_utc)
                attempt["parsed_rows"] = int(len(parsed))
                if not parsed.empty:
                    frames.append(parsed)
                    attempt["ok"] = True
                    attempts.append(attempt)
                    break
            attempts.append(attempt)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out, attempts


def audit_entsoe(ctx: PipelineContext) -> SourceOutcome:
    row = _base_decision("entsoe")
    result = audit_entsoe_prices(ctx.fetched_at_utc)
    parsed = result["parsed"]
    access = result["access"]
    reports = result["reports"]
    credential_status = "present" if os.getenv("ENTSOE_API_KEY") else "missing"
    zones = set(parsed["zone"].dropna()) if not parsed.empty and "zone" in parsed.columns else set()
    decision = access.get("decision") or ("USE_NOW" if zones == {"DE-LU", "ES"} else "USE_NOW_BACKUP" if zones else "SKIP")
    reason = access.get("reason", "")
    method_used = access.get("method_used", "")
    row.update(
        {
            "credential_status": credential_status,
            "access_test_status": "ok" if not parsed.empty else ("credential_missing" if credential_status == "missing" else "failed"),
            "method_used": method_used,
            "endpoint_used": access.get("endpoint_used", ""),
            "auth_method_used": access.get("auth_method_used", "securityToken query parameter" if credential_status == "present" else ""),
            "zones_de_lu_available": "DE-LU" in zones,
            "zones_es_available": "ES" in zones,
            "variables_available": "day_ahead_price_eur_mwh" if not parsed.empty else "",
            "historical_coverage_start": pd.to_datetime(parsed["timestamp_utc"], utc=True).min().isoformat() if not parsed.empty else "",
            "historical_coverage_end": pd.to_datetime(parsed["timestamp_utc"], utc=True).max().isoformat() if not parsed.empty else "",
            "forecast_available": False,
            "time_resolution": ",".join(sorted(set(map(str, parsed.get("resolution_original", pd.Series(dtype=str)).dropna())))) if not parsed.empty else "",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "final_model_allowed": True,
            "license_risk": "medium",
            "leakage_risk": "medium",
            "implementation_difficulty": "medium",
            "use_for_eval_model": bool(zones),
            "use_for_long_term": False,
            "rows_sampled": int(len(parsed)),
            "decision": decision,
            "reason": reason,
            "next_action": "Use as primary official price source; chunk monthly." if bool(zones) else "Use Energy-Charts/OMIE fallback and inspect data_raw_audit/entsoe/access_test.json.",
        }
    )
    manual_items: list[dict[str, str]] = []
    if not parsed.empty:
        ctx.request_log.append(
            {
                "source": "entsoe",
                "endpoint_name": "day_ahead_prices",
                "url": row["endpoint_used"],
                "params_json": json.dumps({"method": method_used, "zones": sorted(zones)}),
                "status_code": "",
                "ok": True,
                "bytes": "",
                "content_type": "",
                "elapsed_seconds": "",
                "error": "",
            }
        )
    elif credential_status == "present":
        manual_items.append(
            {
                "Source": "ENTSO-E",
                "Exact manual file name or page": "Transparency Platform day-ahead prices, documentType A44, DE-LU and ES",
                "Save location": "data_raw/entsoe/manual/",
                "Why needed": reason or "Automated ENTSO-E test failed.",
                "Required for": "evaluation price history if no fallback is selected",
                "Consumer script": "python -m src.scripts.03_clean_selected_sources",
            }
        )
    card = {
        "source": "entsoe",
        "default_decision": row["decision"],
        "final_model_allowed": True,
        "license_risk": "medium",
        "leakage_risk": "medium",
        "credential_env": "ENTSOE_API_KEY",
        "method_used": method_used,
        "endpoint_used": row["endpoint_used"],
        "raw_use": "Frozen local day-ahead price snapshots only.",
        "reports": reports,
        "access": access,
    }
    _write_source_card("entsoe", card)
    return SourceOutcome("entsoe", row, parsed, access, manual_items, card)


def _open_meteo_attempts(kind: str) -> list[dict[str, Any]]:
    base = {
        "hourly": ",".join(OPEN_METEO_VARIABLES),
        "timezone": "UTC",
    }
    if kind == "historical_forecast":
        return [
            {"url": OPEN_METEO_HISTORICAL_FORECAST_URL, "params_extra": {"models": "ecmwf_ifs025"}, "requested": "ecmwf_ifs025"},
            {"url": OPEN_METEO_HISTORICAL_FORECAST_URL, "params_extra": {"models": "best_match"}, "requested": "best_match"},
            {"url": OPEN_METEO_HISTORICAL_FORECAST_URL, "params_extra": {}, "requested": "api_default"},
        ]
    return [
        {"url": OPEN_METEO_ECMWF_URL, "params_extra": {}, "requested": "ecmwf_endpoint_default"},
        {"url": OPEN_METEO_LIVE_URL, "params_extra": {"models": "ecmwf_ifs025"}, "requested": "ecmwf_ifs025"},
        {"url": OPEN_METEO_LIVE_URL, "params_extra": {}, "requested": "api_default"},
    ]


def _payload_to_weather_point(
    payload: dict[str, Any],
    zone: str,
    point: tuple[str, float, float, float],
    fetched_at_utc: pd.Timestamp,
    forecast_endpoint: str,
    forecast_model_requested: str,
    forecast_model_used: str,
) -> pd.DataFrame:
    name, _lat, _lon, weight = point
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    out = pd.DataFrame({"timestamp_utc": pd.to_datetime(times, utc=True, errors="coerce")})
    for variable in OPEN_METEO_VARIABLES:
        out[variable] = pd.to_numeric(pd.Series(hourly.get(variable, [pd.NA] * len(out))), errors="coerce")
    out["zone"] = zone
    out["point_name"] = name
    out["point_weight"] = weight
    out["source"] = "open_meteo"
    out["forecast_endpoint"] = forecast_endpoint
    out["forecast_model_requested"] = forecast_model_requested
    out["forecast_model_used"] = forecast_model_used
    out["fetched_at_utc"] = fetched_at_utc
    out["available_at_utc"] = fetched_at_utc
    return out.dropna(subset=["timestamp_utc"])


def _aggregate_weather(points: list[pd.DataFrame]) -> pd.DataFrame:
    if not points:
        return pd.DataFrame()
    raw = pd.concat(points, ignore_index=True)
    if raw.empty:
        return raw
    weighted = raw.copy()
    for variable in OPEN_METEO_VARIABLES:
        weighted[variable] = weighted[variable] * weighted["point_weight"]
    agg = weighted.groupby(["zone", "timestamp_utc"], as_index=False).agg(
        **{variable: (variable, "sum") for variable in OPEN_METEO_VARIABLES},
        source=("source", "first"),
        forecast_endpoint=("forecast_endpoint", lambda x: ",".join(sorted(set(map(str, x))))),
        forecast_model_requested=("forecast_model_requested", lambda x: ",".join(sorted(set(map(str, x))))),
        forecast_model_used=("forecast_model_used", lambda x: ",".join(sorted(set(map(str, x))))),
        fetched_at_utc=("fetched_at_utc", "max"),
        available_at_utc=("available_at_utc", "max"),
        point_count=("point_name", "nunique"),
    )
    return agg


def fetch_open_meteo_weighted(
    ctx: PipelineContext,
    kind: str,
    start_date: str,
    end_date: str,
    dataset_prefix: str,
    all_points: bool = True,
    mirror_dir: Path | None = None,
    mirror_source_subdir: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    session = requests.Session()
    point_frames: list[pd.DataFrame] = []
    reports: list[dict[str, Any]] = []
    for zone, points in WEATHER_POINTS.items():
        selected_points = points if all_points else [points[0]]
        for point in selected_points:
            name, lat, lon, _weight = point
            errors: list[dict[str, Any]] = []
            for attempt in _open_meteo_attempts(kind):
                params = {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "timezone": "UTC",
                    "hourly": ",".join(OPEN_METEO_VARIABLES),
                    **attempt["params_extra"],
                }
                response = _request_get(ctx, session, "open_meteo", f"{kind}_{attempt['requested']}", attempt["url"], params=params, timeout=60)
                if response is None:
                    errors.append({"model": attempt["requested"], "error": "request exception"})
                    continue
                if response.status_code >= 400:
                    errors.append({"model": attempt["requested"], "status_code": response.status_code, "text": response.text[:500]})
                    continue
                try:
                    payload = response.json()
                except Exception as exc:
                    errors.append({"model": attempt["requested"], "error": f"json parse failed: {exc!r}"})
                    continue
                raw_path = _save_json_snapshot("open_meteo", f"{dataset_prefix}_{kind}_{zone}_{name}", payload, ctx.fetched_at_utc)
                if mirror_dir is not None:
                    mirror = mirror_dir / "open_meteo" if mirror_source_subdir else mirror_dir
                    mirror.mkdir(parents=True, exist_ok=True)
                    (mirror / raw_path.name).write_text(raw_path.read_text(encoding="utf-8"), encoding="utf-8")
                frame = _payload_to_weather_point(
                    payload,
                    zone,
                    point,
                    ctx.fetched_at_utc,
                    attempt["url"],
                    attempt["requested"],
                    payload.get("generationtime_ms") and attempt["requested"] or attempt["requested"],
                )
                reports.append(
                    {
                        "zone": zone,
                        "point": name,
                        "kind": kind,
                        "ok": not frame.empty,
                        "rows": int(len(frame)),
                        "forecast_endpoint": attempt["url"],
                        "forecast_model_requested": attempt["requested"],
                        "forecast_model_used": attempt["requested"],
                        "raw_snapshot_path": str(raw_path),
                    }
                )
                if not frame.empty:
                    point_frames.append(frame)
                    break
            else:
                reports.append({"zone": zone, "point": name, "kind": kind, "ok": False, "errors": errors})
    out = _aggregate_weather(point_frames)
    if not out.empty:
        out_path = write_parquet_or_csv(out, DATA_RAW_DIR / "open_meteo" / f"{dataset_prefix}_{kind}_weighted__fetched_{_stamp(ctx.fetched_at_utc)}.csv")
        if mirror_dir is not None:
            mirror = mirror_dir / "open_meteo" if mirror_source_subdir else mirror_dir
            mirror.mkdir(parents=True, exist_ok=True)
            out.to_csv(mirror / Path(out_path).name, index=False)
        reports.append({"kind": kind, "weighted_output_path": str(out_path), "weighted_rows": int(len(out))})
    return out, reports


def audit_open_meteo(ctx: PipelineContext) -> SourceOutcome:
    start = pd.Timestamp("2026-05-01").date()
    end = (pd.Timestamp(start) + pd.Timedelta(days=max(1, min(ctx.max_test_days, 3)) - 1)).date()
    one_point, one_reports = fetch_open_meteo_weighted(ctx, "historical_forecast", start.isoformat(), end.isoformat(), "audit_one_point", all_points=False)
    weighted_end = (pd.Timestamp(start) + pd.Timedelta(days=1)).date().isoformat()
    weighted, weighted_reports = fetch_open_meteo_weighted(ctx, "historical_forecast", start.isoformat(), weighted_end, "audit_all_points")
    final_forecast, final_reports = fetch_open_meteo_weighted(ctx, "live_forecast", "2026-05-11", "2026-05-11", "audit_eval_forecast")
    parsed = pd.concat([df for df in (one_point, weighted, final_forecast) if not df.empty], ignore_index=True) if any(not df.empty for df in (one_point, weighted, final_forecast)) else pd.DataFrame()
    row = _base_decision("open_meteo")
    row.update(
        {
            "access_test_status": "ok" if not weighted.empty and not final_forecast.empty else "failed",
            "credential_status": "not_required",
            "zones_de_lu_available": bool((parsed.get("zone", pd.Series(dtype=str)) == "DE-LU").any()),
            "zones_es_available": bool((parsed.get("zone", pd.Series(dtype=str)) == "ES").any()),
            "variables_available": ",".join(OPEN_METEO_VARIABLES),
            "historical_coverage_start": pd.to_datetime(parsed["timestamp_utc"], utc=True).min().isoformat() if not parsed.empty else "",
            "historical_coverage_end": pd.to_datetime(parsed["timestamp_utc"], utc=True).max().isoformat() if not parsed.empty else "",
            "forecast_available": not final_forecast.empty,
            "time_resolution": "hourly",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "final_model_allowed": True,
            "license_risk": "low",
            "leakage_risk": "low",
            "implementation_difficulty": "low",
            "use_for_eval_model": not weighted.empty and not final_forecast.empty,
            "decision": "USE_NOW" if not weighted.empty and not final_forecast.empty else "MANUAL_NEEDED",
            "reason": "Historical forecast and final-window forecast endpoints returned weighted hourly weather features." if not weighted.empty and not final_forecast.empty else "Open-Meteo did not return both historical and final forecast samples.",
            "next_action": "Use monthly selected-download chunks plus final eval forecast." if not weighted.empty and not final_forecast.empty else "Retry public Open-Meteo endpoints or manually cache weather forecasts.",
        }
    )
    access = {"source": "open_meteo", "ok": row["decision"] == "USE_NOW", "reports": one_reports + weighted_reports + final_reports, "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "open_meteo" / "access_test.json", access)
    reports = _write_reports("open_meteo", parsed, "Open-Meteo historical forecast and live/ECMWF forecast access tests.")
    card = {
        "source": "open_meteo",
        "default_decision": row["decision"],
        "final_model_allowed": True,
        "license_risk": "low",
        "leakage_risk": "low when available_at_utc=fetched_at_utc <= AS_OF_UTC",
        "variables": OPEN_METEO_VARIABLES,
        "reports": reports,
        "access": access,
    }
    _write_source_card("open_meteo", card)
    return SourceOutcome("open_meteo", row, parsed, access, [], card)


def _parse_energy_charts_price(payload: Any, zone: str, fetched_at_utc: pd.Timestamp) -> pd.DataFrame:
    if isinstance(payload, dict) and "unix_seconds" in payload and "price" in payload:
        out = pd.DataFrame(
            {
                "zone": zone,
                "timestamp_utc": pd.to_datetime(payload["unix_seconds"], unit="s", utc=True, errors="coerce"),
                "price_eur_mwh": pd.to_numeric(pd.Series(payload["price"]), errors="coerce"),
            }
        )
    elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
        raw = pd.json_normalize(payload["data"])
        time_col = next((col for col in raw.columns if col in {"unix_seconds", "timestamp", "datetime", "time"}), None)
        price_col = next((col for col in raw.columns if str(col).lower() in {"price", "value", "price_eur_mwh"}), None)
        if time_col is None or price_col is None:
            return pd.DataFrame()
        if time_col == "unix_seconds":
            ts = pd.to_datetime(raw[time_col], unit="s", utc=True, errors="coerce")
        else:
            ts = pd.to_datetime(raw[time_col], utc=True, errors="coerce")
        out = pd.DataFrame({"zone": zone, "timestamp_utc": ts, "price_eur_mwh": pd.to_numeric(raw[price_col], errors="coerce")})
    else:
        return pd.DataFrame()
    out = out.dropna(subset=["timestamp_utc", "price_eur_mwh"])
    if out.empty:
        return out
    out["source"] = "energy_charts"
    out["fetched_at_utc"] = fetched_at_utc
    out["available_at_utc"] = out["timestamp_utc"].map(_availability_for_day_ahead)
    diffs = out.sort_values("timestamp_utc").groupby("zone")["timestamp_utc"].diff().dropna()
    out["resolution_original"] = "15min" if not diffs.empty and diffs.min() <= pd.Timedelta(minutes=15) else "hourly"
    out["aggregated_from_15min_flag"] = False
    if (out["resolution_original"] == "15min").any():
        hourly = aggregate_15min_prices_to_hourly(out, "timestamp_utc", "price_eur_mwh")
        hourly["source"] = "energy_charts"
        hourly["fetched_at_utc"] = fetched_at_utc
        hourly["available_at_utc"] = hourly["timestamp_utc"].map(_availability_for_day_ahead)
        hourly["resolution_original"] = "15min"
        return hourly
    return out


def _fetch_energy_charts_prices(ctx: PipelineContext, start_date: str, end_date: str, dataset_prefix: str, mirror_dir: Path | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    session = requests.Session()
    frames: list[pd.DataFrame] = []
    attempts: list[dict[str, Any]] = []
    candidates = {"DE-LU": ["DE-LU", "DE"], "ES": ["ES"]}
    for zone, bzn_candidates in candidates.items():
        for bzn in bzn_candidates:
            params = {"bzn": bzn, "start": start_date, "end": end_date}
            response = _request_get(ctx, session, "energy_charts", "price", f"{ENERGY_CHARTS_BASE_URL}/price", params=params, timeout=45)
            attempt: dict[str, Any] = {"zone": zone, "bzn": bzn, "ok": False}
            if response is None:
                attempt["error"] = "request exception"
                attempts.append(attempt)
                continue
            attempt.update({"status_code": response.status_code, "bytes": len(response.content)})
            if response.status_code < 400:
                try:
                    payload = response.json()
                except Exception:
                    payload = {"text": response.text[:10000]}
                raw_path = _save_json_snapshot("energy_charts", f"{dataset_prefix}_price_{zone}_{bzn}", payload, ctx.fetched_at_utc)
                if mirror_dir is not None:
                    mirror = mirror_dir / "energy_charts"
                    mirror.mkdir(parents=True, exist_ok=True)
                    (mirror / raw_path.name).write_text(raw_path.read_text(encoding="utf-8"), encoding="utf-8")
                parsed = _parse_energy_charts_price(payload, zone, ctx.fetched_at_utc)
                attempt["raw_snapshot_path"] = str(raw_path)
                attempt["parsed_rows"] = int(len(parsed))
                if not parsed.empty:
                    frames.append(parsed)
                    attempt["ok"] = True
                    attempts.append(attempt)
                    break
            else:
                attempt["text"] = response.text[:500]
            attempts.append(attempt)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), attempts


def audit_energy_charts(ctx: PipelineContext) -> SourceOutcome:
    parsed, attempts = _fetch_energy_charts_prices(ctx, "2026-05-04", "2026-05-06", "audit")
    row = _base_decision("energy_charts")
    de_ok = bool((parsed.get("zone", pd.Series(dtype=str)) == "DE-LU").any())
    es_ok = bool((parsed.get("zone", pd.Series(dtype=str)) == "ES").any())
    if de_ok and es_ok:
        decision = "USE_NOW_BACKUP"
        reason = "Energy-Charts returned parseable DE-LU/DE and ES day-ahead prices."
        use_eval = True
    elif de_ok:
        decision = "USE_NOW_BACKUP"
        reason = "Energy-Charts returned parseable DE-LU/DE prices only; usable as DE backup."
        use_eval = False
    else:
        decision = "SKIP"
        reason = "Energy-Charts price endpoint did not return enough parseable target-zone price data."
        use_eval = False
    row.update(
        {
            "access_test_status": "ok" if not parsed.empty else "failed",
            "zones_de_lu_available": de_ok,
            "zones_es_available": es_ok,
            "variables_available": "day_ahead_price_eur_mwh" if not parsed.empty else "",
            "historical_coverage_start": pd.to_datetime(parsed["timestamp_utc"], utc=True).min().isoformat() if not parsed.empty else "",
            "historical_coverage_end": pd.to_datetime(parsed["timestamp_utc"], utc=True).max().isoformat() if not parsed.empty else "",
            "time_resolution": ",".join(sorted(set(map(str, parsed.get("resolution_original", pd.Series(dtype=str)))))) if not parsed.empty else "",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "license_risk": "medium",
            "use_for_eval_model": use_eval,
            "decision": decision,
            "reason": reason,
            "next_action": "Use only if ENTSO-E fails; verify market area semantics before final modeling." if decision != "SKIP" else "Do not block pipeline; rely on ENTSO-E/OMIE.",
        }
    )
    access = {"source": "energy_charts", "ok": not parsed.empty, "attempts": attempts, "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "energy_charts" / "access_test.json", access)
    reports = _write_reports("energy_charts", parsed, "Energy-Charts /price access test.")
    card = {"source": "energy_charts", "default_decision": decision, "final_model_allowed": True, "license_risk": "medium", "reports": reports, "access": access}
    _write_source_card("energy_charts", card)
    return SourceOutcome("energy_charts", row, parsed, access, [], card)


def _parse_omie_text(text: str, fetched_at_utc: pd.Timestamp) -> pd.DataFrame:
    if not text.strip():
        return pd.DataFrame()
    first_line = text.splitlines()[0].strip().upper()
    if first_line.startswith("MARGINALPDBC"):
        try:
            raw = pd.read_csv(
                StringIO(text),
                sep=";",
                decimal=",",
                skiprows=1,
                header=None,
                names=["year", "month", "day", "period", "spain", "portugal", "empty"],
                engine="python",
            )
        except Exception:
            return pd.DataFrame()
        raw = raw.dropna(subset=["year", "month", "day", "period", "spain"], how="any")
        if raw.empty:
            return pd.DataFrame()
        max_period = pd.to_numeric(raw["period"], errors="coerce").max()
        step = pd.Timedelta(minutes=15) if pd.notna(max_period) and max_period > 25 else pd.Timedelta(hours=1)
        rows = []
        for item in raw.itertuples(index=False):
            try:
                local_midnight = datetime(int(item.year), int(item.month), int(item.day), 0, 0, tzinfo=MADRID_TZ)
                ts = pd.Timestamp(local_midnight).tz_convert("UTC") + (int(item.period) - 1) * step
                rows.append(
                    {
                        "zone": "ES",
                        "timestamp_utc": ts,
                        "price_eur_mwh": pd.to_numeric(item.spain, errors="coerce"),
                        "source": "omie",
                        "fetched_at_utc": fetched_at_utc,
                        "available_at_utc": _availability_for_day_ahead(ts, MADRID_TZ),
                        "resolution_original": "15min" if step == pd.Timedelta(minutes=15) else "hourly",
                        "aggregated_from_15min_flag": False,
                    }
                )
            except Exception:
                continue
        out = pd.DataFrame(rows).dropna(subset=["timestamp_utc", "price_eur_mwh"]) if rows else pd.DataFrame()
        if out.empty or step != pd.Timedelta(minutes=15):
            return out
        hourly = aggregate_15min_prices_to_hourly(out, "timestamp_utc", "price_eur_mwh")
        hourly["source"] = "omie"
        hourly["fetched_at_utc"] = fetched_at_utc
        hourly["available_at_utc"] = hourly["timestamp_utc"].map(lambda ts: _availability_for_day_ahead(ts, MADRID_TZ))
        hourly["resolution_original"] = "15min"
        return hourly
    try:
        raw = pd.read_csv(StringIO(text), sep=";", decimal=",", engine="python")
    except Exception:
        try:
            raw = pd.read_csv(StringIO(text), sep=None, decimal=",", engine="python")
        except Exception:
            return pd.DataFrame()
    raw.columns = [str(col).strip() for col in raw.columns]
    lower = {col.lower(): col for col in raw.columns}
    date_col = lower.get("día") or lower.get("dia") or lower.get("date") or lower.get("fecha")
    hour_col = lower.get("hora") or lower.get("hour")
    price_col = lower.get("españa") or lower.get("espana") or lower.get("spain") or lower.get("precio")
    if date_col is None or hour_col is None or price_col is None:
        return pd.DataFrame()
    rows = []
    for item in raw.itertuples(index=False):
        values = dict(zip(raw.columns, item, strict=False))
        try:
            day = pd.to_datetime(values[date_col], dayfirst=True, errors="raise").date()
            hour = int(values[hour_col])
            local_ts = datetime(day.year, day.month, day.day, hour - 1, 0, tzinfo=MADRID_TZ)
            ts = pd.Timestamp(local_ts).tz_convert("UTC")
            price = pd.to_numeric(values[price_col], errors="coerce")
        except Exception:
            continue
        rows.append(
            {
                "zone": "ES",
                "timestamp_utc": ts,
                "price_eur_mwh": price,
                "source": "omie",
                "fetched_at_utc": fetched_at_utc,
                "available_at_utc": _availability_for_day_ahead(ts, MADRID_TZ),
                "resolution_original": "hourly",
                "aggregated_from_15min_flag": False,
            }
        )
    return pd.DataFrame(rows).dropna(subset=["timestamp_utc", "price_eur_mwh"]) if rows else pd.DataFrame()


def _fetch_omie_prices(ctx: PipelineContext, start_date: str, end_date: str, dataset_prefix: str, mirror_dir: Path | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    session = requests.Session()
    frames: list[pd.DataFrame] = []
    attempts: list[dict[str, Any]] = []
    for day in pd.date_range(start_date, end_date, freq="D"):
        ymd = day.strftime("%Y%m%d")
        urls = [
            f"https://www.omie.es/es/file-download?parents%5B0%5D=marginalpdbc&filename=marginalpdbc_{ymd}.1",
            f"https://www.omie.es/pt/file-download?parents%5B0%5D=marginalpdbc&filename=marginalpdbc_{ymd}.1",
        ]
        for url in urls:
            response = _request_get(ctx, session, "omie", "marginalpdbc", url, timeout=45)
            attempt: dict[str, Any] = {"date": day.date().isoformat(), "url": url, "ok": False}
            if response is None:
                attempt["error"] = "request exception"
                attempts.append(attempt)
                continue
            attempt.update({"status_code": response.status_code, "bytes": len(response.content)})
            if response.status_code < 400 and response.text.strip() and "html" not in response.headers.get("content-type", "").lower():
                raw_path = _save_text_snapshot("omie", f"{dataset_prefix}_marginalpdbc_{ymd}", response.text, ctx.fetched_at_utc, suffix=".csv")
                if mirror_dir is not None:
                    mirror = mirror_dir / "omie"
                    mirror.mkdir(parents=True, exist_ok=True)
                    (mirror / raw_path.name).write_text(raw_path.read_text(encoding="utf-8"), encoding="utf-8")
                parsed = _parse_omie_text(response.text, ctx.fetched_at_utc)
                attempt["raw_snapshot_path"] = str(raw_path)
                attempt["parsed_rows"] = int(len(parsed))
                if not parsed.empty:
                    frames.append(parsed)
                    attempt["ok"] = True
                    attempts.append(attempt)
                    break
            else:
                attempt["text"] = response.text[:300]
            attempts.append(attempt)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), attempts


def _write_source_manual(source: str, title: str, body: str) -> Path:
    path = DATA_RAW_AUDIT_DIR / source / "manual_download_needed.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")
    return path


def audit_omie(ctx: PipelineContext) -> SourceOutcome:
    parsed, attempts = _fetch_omie_prices(ctx, "2026-05-04", "2026-05-06", "audit")
    row = _base_decision("omie")
    manual_items: list[dict[str, str]] = []
    if parsed.empty:
        manual_path = _write_source_manual(
            "omie",
            "OMIE manual download needed",
            "Download official OMIE day-ahead marginal price files `marginalpdbc_YYYYMMDD.1` for the needed Spanish delivery dates from https://www.omie.es/ and save them under `data_raw/omie/manual/`. Required audit test dates: 2026-05-04 through 2026-05-06. The cleaning script expects rows mappable to delivery timestamp and EUR/MWh price; if quarter-hour rows are provided they will be averaged hourly.",
        )
        manual_items.append(
            {
                "Source": "OMIE",
                "Exact manual file name or page": "marginalpdbc_YYYYMMDD.1 from https://www.omie.es/",
                "Save location": "data_raw/omie/manual/",
                "Why needed": "Automated OMIE file endpoint did not return parseable Spanish hourly prices.",
                "Required for": "evaluation fallback for ES if ENTSO-E fails",
                "Consumer script": "python -m src.scripts.03_clean_selected_sources",
            }
        )
        decision = "MANUAL_NEEDED"
        reason = f"Automatic OMIE download/parse failed; see {manual_path}."
    else:
        decision = "USE_NOW"
        reason = "OMIE marginalpdbc files downloaded and parsed for Spanish day-ahead prices."
    row.update(
        {
            "access_test_status": "ok" if not parsed.empty else "failed",
            "zones_de_lu_available": False,
            "zones_es_available": not parsed.empty,
            "variables_available": "day_ahead_price_eur_mwh" if not parsed.empty else "",
            "historical_coverage_start": pd.to_datetime(parsed["timestamp_utc"], utc=True).min().isoformat() if not parsed.empty else "",
            "historical_coverage_end": pd.to_datetime(parsed["timestamp_utc"], utc=True).max().isoformat() if not parsed.empty else "",
            "time_resolution": "hourly" if not parsed.empty else "",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "license_risk": "medium",
            "use_for_eval_model": not parsed.empty,
            "decision": decision,
            "reason": reason,
            "next_action": "Use as ES fallback if ENTSO-E is unavailable." if not parsed.empty else "Place manual files under data_raw/omie/manual/ and rerun cleaning.",
        }
    )
    access = {"source": "omie", "ok": not parsed.empty, "attempts": attempts, "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "omie" / "access_test.json", access)
    reports = _write_reports("omie", parsed, "OMIE Spanish day-ahead marginal price access test.")
    card = {"source": "omie", "default_decision": decision, "final_model_allowed": True, "license_risk": "medium", "reports": reports, "access": access}
    _write_source_card("omie", card)
    return SourceOutcome("omie", row, parsed, access, manual_items, card)


def _parse_mibgas_csv(text: str, fetched_at_utc: pd.Timestamp) -> pd.DataFrame:
    try:
        raw = pd.read_csv(StringIO(text), sep=None, engine="python", decimal=",")
    except Exception:
        return pd.DataFrame()
    if raw.empty:
        return pd.DataFrame()
    columns = list(raw.columns)
    lower = {str(col).lower().strip(): col for col in columns}
    date_col = next((col for key, col in lower.items() if key in {"date", "gas day", "gas_day", "trading day", "fecha"} or "gas day" in key or "fecha" in key), None)
    price_col = next((col for key, col in lower.items() if "price" in key or "precio" in key or "index" in key), None)
    volume_col = next((col for key, col in lower.items() if "volume" in key or "volumen" in key), None)
    if date_col is None or price_col is None:
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], dayfirst=True, errors="coerce").dt.date.astype("string"),
            "regional_gas_proxy": pd.to_numeric(raw[price_col], errors="coerce"),
            "volume_index": pd.to_numeric(raw[volume_col], errors="coerce") if volume_col else pd.NA,
            "source": "mibgas",
            "fetched_at_utc": fetched_at_utc,
            "available_at_utc": fetched_at_utc,
        }
    )
    return out.dropna(subset=["date", "regional_gas_proxy"])


def _fetch_mibgas(ctx: PipelineContext, mirror_dir: Path | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    session = requests.Session()
    attempts: list[dict[str, Any]] = []
    candidate_urls = [
        "https://www.mibgas.es/en/file-access/MIBGAS_Data.csv",
        "https://www.mibgas.es/file-access/MIBGAS_Data.csv",
        "https://www.mibgas.es/en/file-access",
        "https://www.mibgas.es/file-access",
    ]
    discovered: list[str] = []
    for url in candidate_urls:
        response = _request_get(ctx, session, "mibgas", "candidate", url, timeout=45)
        attempt: dict[str, Any] = {"url": url, "ok": False}
        if response is None:
            attempt["error"] = "request exception"
            attempts.append(attempt)
            continue
        attempt.update({"status_code": response.status_code, "bytes": len(response.content), "content_type": response.headers.get("content-type")})
        text = response.text
        if response.status_code < 400 and text.strip():
            if ".csv" in text.lower() and "html" in response.headers.get("content-type", "").lower():
                for match in re.findall(r'https?://[^"\']+\.csv[^"\']*|/[^"\']+\.csv[^"\']*', text, flags=re.I):
                    discovered.append(match if match.startswith("http") else f"https://www.mibgas.es{match}")
            parsed = _parse_mibgas_csv(text, ctx.fetched_at_utc)
            if not parsed.empty:
                raw_path = _save_text_snapshot("mibgas", "price_volume_index_raw", text, ctx.fetched_at_utc, suffix=".csv")
                parsed_path = write_parquet_or_csv(parsed, DATA_RAW_DIR / "mibgas" / f"mibgas_daily_gas_proxy__fetched_{_stamp(ctx.fetched_at_utc)}.csv")
                if mirror_dir is not None:
                    mirror = mirror_dir / "mibgas"
                    mirror.mkdir(parents=True, exist_ok=True)
                    (mirror / raw_path.name).write_text(raw_path.read_text(encoding="utf-8"), encoding="utf-8")
                    parsed.to_csv(mirror / Path(parsed_path).name, index=False)
                attempt.update({"ok": True, "raw_snapshot_path": str(raw_path), "parsed_path": str(parsed_path), "parsed_rows": int(len(parsed))})
                attempts.append(attempt)
                return parsed, attempts
        if response is not None and response.status_code >= 400:
            attempt["text"] = response.text[:300]
        attempts.append(attempt)
    for url in discovered[:10]:
        response = _request_get(ctx, session, "mibgas", "discovered_csv", url, timeout=45)
        attempt = {"url": url, "ok": False}
        if response is not None:
            attempt.update({"status_code": response.status_code, "bytes": len(response.content)})
            if response.status_code < 400:
                parsed = _parse_mibgas_csv(response.text, ctx.fetched_at_utc)
                attempt["parsed_rows"] = int(len(parsed))
                if not parsed.empty:
                    raw_path = _save_text_snapshot("mibgas", "price_volume_index_discovered_raw", response.text, ctx.fetched_at_utc, suffix=".csv")
                    parsed_path = write_parquet_or_csv(parsed, DATA_RAW_DIR / "mibgas" / f"mibgas_daily_gas_proxy__fetched_{_stamp(ctx.fetched_at_utc)}.csv")
                    attempt.update({"ok": True, "raw_snapshot_path": str(raw_path), "parsed_path": str(parsed_path)})
                    attempts.append(attempt)
                    return parsed, attempts
        attempts.append(attempt)
    return pd.DataFrame(), attempts


def audit_mibgas(ctx: PipelineContext) -> SourceOutcome:
    parsed, attempts = _fetch_mibgas(ctx)
    row = _base_decision("mibgas")
    manual_items: list[dict[str, str]] = []
    if parsed.empty:
        manual_path = _write_source_manual(
            "mibgas",
            "MIBGAS manual download needed",
            "Download the public CSV for `Price and volume Index per gas day` from the official MIBGAS file-access page and save it under `data_raw/mibgas/manual/`. Keep the original file name and add a sidecar note with download UTC time if the page does not encode it.",
        )
        manual_items.append(
            {
                "Source": "MIBGAS",
                "Exact manual file name or page": "Price and volume Index per gas day CSV from MIBGAS file-access page",
                "Save location": "data_raw/mibgas/manual/",
                "Why needed": "Automated MIBGAS CSV discovery/download failed.",
                "Required for": "optional evaluation fuel proxy",
                "Consumer script": "python -m src.scripts.03_clean_selected_sources",
            }
        )
        decision = "MANUAL_NEEDED"
        reason = f"Automated MIBGAS CSV discovery failed; see {manual_path}."
    else:
        decision = "USE_NOW"
        reason = "MIBGAS daily gas proxy CSV parsed."
    row.update(
        {
            "access_test_status": "ok" if not parsed.empty else "failed",
            "variables_available": "regional_gas_proxy,volume_index" if not parsed.empty else "",
            "historical_coverage_start": parsed["date"].min() if not parsed.empty else "",
            "historical_coverage_end": parsed["date"].max() if not parsed.empty else "",
            "time_resolution": "daily" if not parsed.empty else "",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "use_for_eval_model": not parsed.empty,
            "license_risk": "medium",
            "decision": decision,
            "reason": reason,
            "next_action": "Use as daily gas proxy after cleaning." if not parsed.empty else "Manual CSV download.",
        }
    )
    access = {"source": "mibgas", "ok": not parsed.empty, "attempts": attempts, "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "mibgas" / "access_test.json", access)
    reports = _write_reports("mibgas", parsed, "MIBGAS daily gas proxy access test.")
    card = {"source": "mibgas", "default_decision": decision, "final_model_allowed": True, "license_risk": "medium", "reports": reports, "access": access}
    _write_source_card("mibgas", card)
    return SourceOutcome("mibgas", row, parsed, access, manual_items, card)


def audit_ember(ctx: PipelineContext) -> SourceOutcome:
    row = _base_decision("ember")
    result = audit_ember_api(ctx.fetched_at_utc)
    parsed = result["parsed"]
    access = result["access"]
    success = not parsed.empty
    token = os.getenv("EMBER_API_KEY")
    row.update(
        {
            "access_test_status": "ok" if success else ("credential_missing" if not token else "failed"),
            "credential_status": "present" if token else "missing",
            "method_used": "http-discovery",
            "endpoint_used": access.get("endpoint_used", ""),
            "auth_method_used": access.get("auth_method_used", ""),
            "variables_available": "generation,demand,emissions_or_carbon_intensity" if success else "",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "final_model_allowed": True,
            "license_risk": "medium",
            "use_for_eval_model": False,
            "use_for_long_term": success,
            "rows_sampled": int(len(parsed)),
            "decision": access.get("decision", "USE_LATER_LONG_TERM" if success else "SKIP"),
            "reason": access.get("reason", "Ember API endpoint tests failed."),
            "next_action": "Keep out of short-horizon eval model; use in long-term notebook context." if success else "Use manual Ember CSV fallback if long-term module needs it.",
        }
    )
    matrix_path = DATA_RAW_AUDIT_DIR / "ember" / "auth_endpoint_matrix.csv"
    if matrix_path.exists():
        try:
            matrix = pd.read_csv(matrix_path)
            for item in matrix.to_dict(orient="records"):
                ctx.request_log.append(
                    {
                        "source": "ember",
                        "endpoint_name": item.get("auth_method_name", ""),
                        "url": item.get("url", ""),
                        "params_json": item.get("params_json", "{}"),
                        "status_code": item.get("status_code", ""),
                        "ok": bool(item.get("success", False)),
                        "bytes": item.get("response_bytes", ""),
                        "content_type": item.get("content_type", ""),
                        "elapsed_seconds": "",
                        "error": item.get("error", ""),
                    }
                )
        except Exception:
            pass
    reports = result["reports"]
    card = result["source_card"]
    manual_items = []
    if not success:
        manual_items.append(
            {
                "Source": "Ember",
                "Exact manual file name or page": "Ember Yearly Electricity Data and Monthly Electricity Data CSV files",
                "Save location": "data_raw/ember/manual/",
                "Why needed": row["reason"],
                "Required for": "long-term only",
                "Consumer script": "python -m src.scripts.03_clean_selected_sources",
            }
        )
    _write_source_card("ember", card)
    return SourceOutcome("ember", row, parsed, access, manual_items, card)


def audit_eurostat(ctx: PipelineContext) -> SourceOutcome:
    session = requests.Session()
    attempts: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    candidates = [
        ("nrg_cb_e", {"geo": "DE", "time": "2024", "freq": "A"}),
        ("nrg_cb_e", {"geo": "ES", "time": "2024", "freq": "A"}),
        ("nrg_pc_204", {"geo": "DE", "time": "2024", "freq": "A"}),
        ("nrg_pc_204", {"geo": "ES", "time": "2024", "freq": "A"}),
    ]
    for dataset, params in candidates:
        response = _request_get(ctx, session, "eurostat", dataset, f"{EUROSTAT_BASE_URL}/{dataset}", params=params, timeout=45)
        attempt: dict[str, Any] = {"dataset": dataset, "params": params, "ok": False}
        if response is None:
            attempt["error"] = "request exception"
            attempts.append(attempt)
            continue
        attempt.update({"status_code": response.status_code, "bytes": len(response.content)})
        if response.status_code < 400:
            try:
                payload = response.json()
                raw_path = _save_json_snapshot("eurostat", f"audit_{dataset}_{params['geo']}", payload, ctx.fetched_at_utc)
                frame = pd.DataFrame(
                    {
                        "source": ["eurostat"],
                        "dataset": [dataset],
                        "geo": [params["geo"]],
                        "time": [params["time"]],
                        "fetched_at_utc": [ctx.fetched_at_utc],
                        "available_at_utc": [ctx.fetched_at_utc],
                        "raw_snapshot_path": [str(raw_path)],
                        "json_keys": [",".join(payload.keys()) if isinstance(payload, dict) else ""],
                    }
                )
                frames.append(frame)
                attempt.update({"ok": True, "raw_snapshot_path": str(raw_path), "parsed_rows": 1})
            except Exception as exc:
                attempt["parse_error"] = repr(exc)
        else:
            attempt["text"] = response.text[:500]
        attempts.append(attempt)
    parsed = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    success = not parsed.empty
    row = _base_decision("eurostat")
    row.update(
        {
            "access_test_status": "ok" if success else "failed",
            "credential_status": "not_required",
            "variables_available": "public_energy_statistics_metadata" if success else "",
            "historical_coverage_start": "2024" if success else "",
            "historical_coverage_end": "2024" if success else "",
            "has_available_at_utc": "available_at_utc" in parsed.columns,
            "final_model_allowed": True,
            "license_risk": "low",
            "use_for_eval_model": False,
            "use_for_long_term": success,
            "decision": "USE_LATER_LONG_TERM" if success else "SKIP",
            "reason": "Eurostat public REST samples fetched for long-term context." if success else "Eurostat sample datasets did not return usable small responses.",
            "next_action": "Use only as long-term context, not short-horizon leakage-sensitive signal." if success else "Do not block selected download.",
        }
    )
    access = {"source": "eurostat", "ok": success, "attempts": attempts, "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "eurostat" / "access_test.json", access)
    reports = _write_reports("eurostat", parsed, "Eurostat public REST API small dataset samples.")
    card = {"source": "eurostat", "default_decision": row["decision"], "final_model_allowed": True, "license_risk": "low", "reports": reports, "access": access}
    _write_source_card("eurostat", card)
    return SourceOutcome("eurostat", row, parsed, access, [], card)


def audit_electricity_maps(ctx: PipelineContext) -> SourceOutcome:
    row = _base_decision("electricity_maps")
    token = os.getenv("ELECTRICITY_MAPS_TOKEN")
    final_allowed = ctx.allow_electricity_maps_final or env_flag("ALLOW_ELECTRICITY_MAPS_FINAL", default=False)
    row.update(
        {
            "credential_status": "present" if token else "missing",
            "final_model_allowed": final_allowed,
            "license_risk": "high",
            "leakage_risk": "medium",
            "use_for_eval_model": False,
            "decision": "PRIVATE_BENCHMARK_ONLY" if token else "MANUAL_NEEDED",
            "reason": "Terms-of-service / ML-training and redistribution risk; audit/private-benchmark only by default.",
            "next_action": "Keep out of final model data unless ALLOW_ELECTRICITY_MAPS_FINAL=true and terms are approved.",
        }
    )
    attempts: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    if token:
        session = requests.Session()
        headers = {"auth-token": token}
        endpoints = [("/v3/zones", {})]
        for zone in ("DE", "DE-LU", "ES"):
            endpoints.extend(
                [
                    ("/v4/price-day-ahead/latest", {"zone": zone}),
                    ("/v4/price-day-ahead/actual", {"zone": zone}),
                    ("/v4/price-day-ahead/forecast", {"zone": zone}),
                    ("/v4/total-load/latest", {"zone": zone}),
                    ("/v4/total-load/forecast", {"zone": zone}),
                ]
            )
        for endpoint, params in endpoints:
            response = _request_get(ctx, session, "electricity_maps", endpoint, f"{ELECTRICITY_MAPS_BASE_URL}{endpoint}", params=params, headers=headers, timeout=45)
            attempt: dict[str, Any] = {"endpoint": endpoint, "params": params, "ok": False}
            if response is None:
                attempt["error"] = "request exception"
                attempts.append(attempt)
                continue
            attempt.update({"status_code": response.status_code, "bytes": len(response.content)})
            if response.status_code < 400:
                try:
                    payload = response.json()
                except Exception:
                    payload = {"text": response.text[:5000]}
                raw_path = _save_json_snapshot("electricity_maps", f"audit_{endpoint.strip('/').replace('/', '_')}_{params.get('zone', 'all')}", payload, ctx.fetched_at_utc, subdir="audit_samples")
                attempt.update({"ok": True, "raw_snapshot_path": str(raw_path)})
                frames.append(
                    pd.DataFrame(
                        {
                            "source": ["electricity_maps"],
                            "endpoint": [endpoint],
                            "zone": [params.get("zone", "")],
                            "fetched_at_utc": [ctx.fetched_at_utc],
                            "available_at_utc": [ctx.fetched_at_utc],
                            "raw_snapshot_path": [str(raw_path)],
                        }
                    )
                )
            else:
                attempt["text"] = response.text[:500]
            attempts.append(attempt)
    parsed = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    row.update(
        {
            "access_test_status": "ok" if not parsed.empty else ("credential_missing" if not token else "failed"),
            "zones_de_lu_available": bool((parsed.get("zone", pd.Series(dtype=str)).isin(["DE-LU", "DE"])).any()) if not parsed.empty else False,
            "zones_es_available": bool((parsed.get("zone", pd.Series(dtype=str)) == "ES").any()) if not parsed.empty else False,
            "variables_available": "price-day-ahead,total-load,zones" if not parsed.empty else "",
            "forecast_available": bool((parsed.get("endpoint", pd.Series(dtype=str)).astype(str).str.contains("forecast")).any()) if not parsed.empty else False,
            "has_available_at_utc": "available_at_utc" in parsed.columns,
        }
    )
    access = {"source": "electricity_maps", "ok": not parsed.empty, "attempts": attempts, "fetched_at_utc": ctx.fetched_at_utc.isoformat(), "final_model_allowed": final_allowed}
    write_json(DATA_RAW_AUDIT_DIR / "electricity_maps" / "access_test.json", access)
    reports = _write_reports("electricity_maps", parsed, "Electricity Maps audit-only/private benchmark endpoint samples.")
    card = {
        "source": "electricity_maps",
        "default_decision": "PRIVATE_BENCHMARK_ONLY",
        "final_model_allowed": final_allowed,
        "license_risk": "high",
        "ml_training_redistribution_risk": "high",
        "reason": "Terms-of-service / ML-training and redistribution risk",
        "reports": reports,
        "access": access,
    }
    _write_source_card("electricity_maps", card)
    return SourceOutcome("electricity_maps", row, parsed, access, [], card)


def audit_eraa_2025(ctx: PipelineContext) -> SourceOutcome:
    from src.audit.inventory_eraa_zip import inventory_eraa_zip

    inventory_path = inventory_eraa_zip()
    parsed = pd.read_csv(inventory_path)
    row = _base_decision("eraa_2025")
    has_zips = not parsed.empty
    row.update(
        {
            "access_test_status": "ok" if has_zips else "manual_files_missing",
            "credential_status": "not_required",
            "variables_available": "zip_inventory" if has_zips else "",
            "has_available_at_utc": False,
            "final_model_allowed": True,
            "license_risk": "medium",
            "leakage_risk": "low",
            "implementation_difficulty": "medium",
            "use_for_eval_model": False,
            "use_for_long_term": has_zips,
            "decision": "USE_LATER_LONG_TERM" if has_zips else "MANUAL_NEEDED",
            "reason": "ERAA zip inventory exists; no bulk extraction performed." if has_zips else "No ERAA zip files found under data_raw/eraa_2025/.",
            "next_action": "Select country/scenario members manually before cleaning." if has_zips else "Place ERAA 2025 zip archives under data_raw/eraa_2025/ and rerun inventory.",
        }
    )
    manual_items = []
    if not has_zips:
        manual_items.append(
            {
                "Source": "ERAA 2025",
                "Exact manual file name or page": "ERAA 2025 zip archives, including ERAA_2025_HourlyENSData.zip if available",
                "Save location": "data_raw/eraa_2025/",
                "Why needed": "No ERAA zip files are currently present for long-term scenario inventory.",
                "Required for": "long-term only",
                "Consumer script": "python -m src.audit.inventory_eraa_zip",
            }
        )
    access = {"source": "eraa_2025", "ok": has_zips, "inventory_path": str(inventory_path), "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
    write_json(DATA_RAW_AUDIT_DIR / "eraa_2025" / "access_test.json", access)
    reports = _write_reports("eraa_2025", parsed, "ERAA zip inventory without extraction.")
    card = {"source": "eraa_2025", "default_decision": row["decision"], "final_model_allowed": True, "license_risk": "medium", "reports": reports, "access": access}
    _write_source_card("eraa_2025", card)
    return SourceOutcome("eraa_2025", row, parsed, access, manual_items, card)


def _write_decision_matrix(outcomes: list[SourceOutcome]) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        rows.append({col: outcome.decision_row.get(col, "") for col in DECISION_COLUMNS})
    matrix = pd.DataFrame(rows, columns=DECISION_COLUMNS)
    path = DATA_RAW_AUDIT_DIR / "source_decision_matrix.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(path, index=False)
    return matrix


def _load_decision_matrix() -> pd.DataFrame:
    path = DATA_RAW_AUDIT_DIR / "source_decision_matrix.csv"
    if not path.exists():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    return pd.read_csv(path)


def _decision_for(matrix: pd.DataFrame, source: str) -> str:
    if matrix.empty or "source" not in matrix.columns:
        return ""
    rows = matrix.loc[matrix["source"] == source, "decision"]
    return str(rows.iloc[0]) if not rows.empty else ""


def _write_request_log(ctx: PipelineContext) -> Path:
    current = pd.DataFrame(ctx.request_log)
    current["run_mode"] = ctx.mode
    current["run_fetched_at_utc"] = ctx.fetched_at_utc.isoformat()
    timestamped = DATA_RAW_AUDIT_DIR / f"request_log_{_safe_name(ctx.mode)}__fetched_{_stamp(ctx.fetched_at_utc)}.csv"
    current.to_csv(timestamped, index=False)

    cumulative = DATA_RAW_AUDIT_DIR / "request_log.csv"
    if cumulative.exists():
        try:
            previous = pd.read_csv(cumulative)
            combined = pd.concat([previous, current], ignore_index=True, sort=False)
            subset = [col for col in ["source", "endpoint_name", "url", "params_json", "status_code", "run_mode", "run_fetched_at_utc"] if col in combined.columns]
            if subset:
                combined = combined.drop_duplicates(subset=subset, keep="last")
        except Exception:
            combined = current
    else:
        combined = current
    combined.to_csv(cumulative, index=False)
    return cumulative


def _write_api_access_report(ctx: PipelineContext, matrix: pd.DataFrame) -> Path:
    path = DATA_RAW_AUDIT_DIR / "api_access_report.md"
    lines = [
        "# API/source access report",
        "",
        f"- mode: `{ctx.mode}`",
        f"- fetched_at_utc: `{ctx.fetched_at_utc.isoformat()}`",
        f"- as_of_utc: `{ctx.as_of_utc.isoformat()}`",
        f"- request_count: {len(ctx.request_log)}",
        "",
    ]
    sections = [
        ("Evaluation Sources", matrix[matrix.get("use_for_eval_model", False).astype(bool)] if "use_for_eval_model" in matrix else pd.DataFrame()),
        ("Long-Term Sources", matrix[matrix.get("use_for_long_term", False).astype(bool)] if "use_for_long_term" in matrix else pd.DataFrame()),
        ("Private Benchmark Sources", matrix[matrix["source"].astype(str).eq("electricity_maps")] if "source" in matrix else pd.DataFrame()),
        (
            "Failed Sources",
            matrix[
                ~matrix["decision"].astype(str).isin(["USE_NOW", "USE_NOW_BACKUP", "USE_LATER_LONG_TERM", "USE_NOW_LONG_TERM", "PRIVATE_BENCHMARK_ONLY"])
            ]
            if "decision" in matrix
            else pd.DataFrame(),
        ),
    ]
    for title, frame in sections:
        lines.extend(
            [
                f"## {title}",
                "",
                "| source | credential_status | access_test_status | method_used | endpoint_used | auth_method_used | rows_sampled | decision | reason |",
                "|---|---|---|---|---|---|---:|---|---|",
            ]
        )
        if frame.empty:
            lines.append("| - | - | - | - | - | - | 0 | - | - |")
        else:
            for row in frame.to_dict(orient="records"):
                lines.append(
                    f"| {row.get('source')} | {row.get('credential_status')} | {row.get('access_test_status')} | "
                    f"{row.get('method_used', '')} | {str(row.get('endpoint_used', '')).replace('|', '/')} | "
                    f"{row.get('auth_method_used', '')} | {row.get('rows_sampled', 0)} | {row.get('decision')} | "
                    f"{str(row.get('reason', '')).replace('|', '/')} |"
                )
        lines.append("")
    lines.extend(
        [
            "Electricity Maps is audit/private-benchmark only by default and is excluded from final model data unless `ALLOW_ELECTRICITY_MAPS_FINAL=true` is explicitly set and terms are approved.",
            "",
            "Raw API responses are frozen under `data_raw/<source>/` with fetched timestamps in file names; parsed tables carry `timestamp_utc` and/or `available_at_utc` where applicable.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_manual_download_report(outcomes: list[SourceOutcome]) -> Path:
    path = DATA_RAW_AUDIT_DIR / "manual_download_needed.md"
    items = []
    for outcome in outcomes:
        items.extend(outcome.manual_items)
    items.extend(
        [
            {
                "Source": "ERAA 2025",
                "Exact manual file name or page": "ERAA 2025 zip archives, including ERAA_2025_HourlyENSData.zip if available",
                "Save location": "data_raw/eraa_2025/",
                "Why needed": "ERAA is a manual adequacy archive; the pipeline inventories zips without bulk extraction.",
                "Required for": "long-term only",
                "Consumer script": "python -m src.audit.inventory_eraa_zip",
            },
            {
                "Source": "Source terms",
                "Exact manual file name or page": "Source license/terms PDFs or saved HTML pages",
                "Save location": "data_raw/manual_downloads/source_terms/",
                "Why needed": "Final approval of ML-training/redistribution rights, especially private/token-gated sources.",
                "Required for": "governance/audit",
                "Consumer script": "manual review",
            },
        ]
    )
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        key = (item["Source"], item["Exact manual file name or page"], item["Save location"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    items = deduped
    lines = ["# Manual downloads still needed", ""]
    if not items:
        lines.append("No manual downloads required by the latest audit.")
    for item in items:
        lines.extend(
            [
                f"## {item['Source']}",
                "",
                f"- Exact manual file name or page: {item['Exact manual file name or page']}",
                f"- Save location: `{item['Save location']}`",
                f"- Why needed: {item['Why needed']}",
                f"- Whether required for evaluation or long-term only: {item['Required for']}",
                f"- Script that will consume it: `{item['Consumer script']}`",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_source_manifest() -> Path:
    rows: list[dict[str, Any]] = []
    for path in sorted(DATA_RAW_DIR.glob("**/*")):
        if not path.is_file():
            continue
        if ".env" in path.parts:
            continue
        rel = path.relative_to(DATA_RAW_DIR)
        source = rel.parts[0] if rel.parts else ""
        match = re.search(r"fetched_(\d{8}T\d{6}Z)", path.name)
        rows.append(
            {
                "source": source,
                "relative_path": str(rel),
                "file_name": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "fetched_at_utc_from_name": match.group(1) if match else "",
                "included_in_final_model_by_default": source != "electricity_maps",
            }
        )
    manifest = pd.DataFrame(rows)
    out = METADATA_DIR / "source_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    return out


def _write_summary_json(ctx: PipelineContext, matrix: pd.DataFrame, extra: dict[str, Any] | None = None) -> Path:
    summary = {
        "mode": ctx.mode,
        "fetched_at_utc": ctx.fetched_at_utc.isoformat(),
        "as_of_utc": ctx.as_of_utc.isoformat(),
        "request_count": len(ctx.request_log),
        "decisions": matrix.to_dict(orient="records"),
        "extra": extra or {},
    }
    return write_json(METADATA_DIR / "api_audit_summary.json", summary)


def _print_summary(matrix: pd.DataFrame) -> None:
    for decision in ["USE_NOW", "USE_NOW_BACKUP", "USE_LATER_LONG_TERM", "PRIVATE_BENCHMARK_ONLY", "MANUAL_NEEDED", "SKIP"]:
        sources = matrix.loc[matrix["decision"] == decision, "source"].tolist() if not matrix.empty else []
        print(f"{decision}: {', '.join(map(str, sources)) if sources else '-'}")


def run_audit(ctx: PipelineContext) -> pd.DataFrame:
    source_functions = [audit_entsoe, audit_open_meteo, audit_energy_charts, audit_omie, audit_mibgas, audit_ember, audit_eurostat, audit_electricity_maps, audit_eraa_2025]
    outcomes: list[SourceOutcome] = []
    for func in source_functions:
        try:
            outcomes.append(func(ctx))
        except Exception as exc:
            source = func.__name__.replace("audit_", "")
            row = _base_decision(source)
            row.update({"access_test_status": "error", "decision": "SKIP", "reason": repr(exc), "next_action": "Inspect structured error report."})
            access = {"source": source, "ok": False, "error": repr(exc), "fetched_at_utc": ctx.fetched_at_utc.isoformat()}
            write_json(DATA_RAW_AUDIT_DIR / source / "access_test.json", access)
            reports = _write_reports(source, pd.DataFrame(), f"Audit crashed with `{exc!r}`.")
            card = {"source": source, "default_decision": "SKIP", "error": repr(exc), "reports": reports}
            _write_source_card(source, card)
            outcomes.append(SourceOutcome(source, row, pd.DataFrame(), access, [], card))
    ctx.outcomes = outcomes
    matrix = _write_decision_matrix(outcomes)
    _write_request_log(ctx)
    _write_api_access_report(ctx, matrix)
    _write_manual_download_report(outcomes)
    _write_source_manifest()
    _write_summary_json(ctx, matrix)
    _print_summary(matrix)
    return matrix


def _write_selected_output(df: pd.DataFrame, source: str, dataset: str, fetched_at_utc: pd.Timestamp, mirror_dir: Path | None = None) -> Path | None:
    if df.empty:
        return None
    path = write_parquet_or_csv(df, DATA_RAW_DIR / source / f"{dataset}__fetched_{_stamp(fetched_at_utc)}.csv")
    if mirror_dir is not None:
        mirror = mirror_dir / source
        mirror.mkdir(parents=True, exist_ok=True)
        df.to_csv(mirror / Path(path).name, index=False)
    return path


def _read_price_snapshots(source: str) -> pd.DataFrame:
    frames = []
    for path in sorted((DATA_RAW_DIR / source).glob("*.csv")):
        if "price" not in path.name.lower() and source != "omie":
            continue
        try:
            raw = pd.read_csv(path)
        except Exception:
            continue
        required = {"zone", "timestamp_utc", "price_eur_mwh"}
        if not required.issubset(raw.columns):
            continue
        raw = raw[list(required)].copy()
        raw["timestamp_utc"] = pd.to_datetime(raw["timestamp_utc"], utc=True, errors="coerce")
        raw["price_eur_mwh"] = pd.to_numeric(raw["price_eur_mwh"], errors="coerce")
        raw["source"] = source
        frames.append(raw.dropna(subset=["zone", "timestamp_utc", "price_eur_mwh"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["zone", "timestamp_utc", "price_eur_mwh", "source"])


def build_price_crosscheck() -> Path:
    entsoe = _read_price_snapshots("entsoe")
    comparisons = []
    if not entsoe.empty:
        entsoe = entsoe.sort_values(["zone", "timestamp_utc"]).drop_duplicates(["zone", "timestamp_utc"], keep="last")
        entsoe = entsoe.rename(columns={"price_eur_mwh": "entsoe_price_eur_mwh"})
        for other_source in ("omie", "energy_charts"):
            other = _read_price_snapshots(other_source)
            if other.empty:
                continue
            other = other.sort_values(["zone", "timestamp_utc"]).drop_duplicates(["zone", "timestamp_utc"], keep="last")
            other = other.rename(columns={"price_eur_mwh": "other_price_eur_mwh"})
            merged = entsoe.merge(other[["zone", "timestamp_utc", "other_price_eur_mwh"]], on=["zone", "timestamp_utc"], how="inner")
            if merged.empty:
                continue
            merged["date_utc"] = merged["timestamp_utc"].dt.date.astype(str)
            merged["abs_diff_eur_mwh"] = (merged["entsoe_price_eur_mwh"] - merged["other_price_eur_mwh"]).abs()
            daily = (
                merged.groupby(["zone", "date_utc"], as_index=False)
                .agg(
                    comparison_source=("zone", lambda _x, src=other_source: src),
                    overlapping_hours=("abs_diff_eur_mwh", "count"),
                    mean_absolute_difference_eur_mwh=("abs_diff_eur_mwh", "mean"),
                    max_absolute_difference_eur_mwh=("abs_diff_eur_mwh", "max"),
                )
            )
            comparisons.append(daily)
    out = pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame(
        columns=["zone", "date_utc", "comparison_source", "overlapping_hours", "mean_absolute_difference_eur_mwh", "max_absolute_difference_eur_mwh"]
    )
    path = DATA_RAW_AUDIT_DIR / "price_crosscheck" / "entsoe_vs_omie_energycharts.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def run_selected_download(ctx: PipelineContext) -> pd.DataFrame:
    matrix = _load_decision_matrix()
    if matrix.empty:
        matrix = run_audit(ctx)
    selected_reports: list[dict[str, Any]] = []
    mirror_dir: Path | None = None

    price_decision = _decision_for(matrix, "entsoe")
    if price_decision in {"USE_NOW", "USE_NOW_BACKUP"}:
        entsoe_report = download_entsoe_selected(ctx.start_date, ctx.end_date, ctx.fetched_at_utc)
        selected_reports.append(entsoe_report)
        ctx.request_log.append(
            {
                "source": "entsoe",
                "endpoint_name": "selected_day_ahead_prices",
                "url": "EntsoePandasClient.query_day_ahead_prices/raw XML fallback",
                "params_json": json.dumps({"start_date": ctx.start_date, "end_date": ctx.end_date}),
                "status_code": "",
                "ok": entsoe_report.get("ok", False),
                "bytes": "",
                "content_type": "",
                "elapsed_seconds": "",
                "error": "",
            }
        )
    if price_decision != "USE_NOW":
        ec_decision = _decision_for(matrix, "energy_charts")
        if ec_decision == "USE_NOW_BACKUP":
            frames = []
            for chunk_start, chunk_end in _month_chunks(ctx.start_date, ctx.end_date):
                parsed, attempts = _fetch_energy_charts_prices(ctx, chunk_start, chunk_end, f"selected_{chunk_start}_{chunk_end}")
                if not parsed.empty:
                    frames.append(parsed)
                selected_reports.append({"source": "energy_charts", "chunk_start": chunk_start, "chunk_end": chunk_end, "rows": int(len(parsed)), "attempts": attempts})
            combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            _write_selected_output(combined, "energy_charts", "energy_charts_day_ahead_prices_selected", ctx.fetched_at_utc)
            _write_reports("energy_charts", combined, "Selected-download Energy-Charts backup prices.")
        if _decision_for(matrix, "omie") == "USE_NOW":
            frames = []
            for chunk_start, chunk_end in _month_chunks(ctx.start_date, ctx.end_date):
                parsed, attempts = _fetch_omie_prices(ctx, chunk_start, chunk_end, f"selected_{chunk_start}_{chunk_end}")
                if not parsed.empty:
                    frames.append(parsed)
                selected_reports.append({"source": "omie", "chunk_start": chunk_start, "chunk_end": chunk_end, "rows": int(len(parsed)), "attempts": attempts})
            combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            _write_selected_output(combined, "omie", "omie_day_ahead_prices_selected", ctx.fetched_at_utc)
            _write_reports("omie", combined, "Selected-download OMIE Spanish prices.")
    elif _decision_for(matrix, "omie") == "USE_NOW":
        # Keep OMIE as an ES cross-check even when ENTSO-E is primary.
        frames = []
        for chunk_start, chunk_end in _month_chunks(ctx.start_date, ctx.end_date):
            parsed, attempts = _fetch_omie_prices(ctx, chunk_start, chunk_end, f"crosscheck_{chunk_start}_{chunk_end}")
            if not parsed.empty:
                frames.append(parsed)
            selected_reports.append({"source": "omie", "purpose": "crosscheck", "chunk_start": chunk_start, "chunk_end": chunk_end, "rows": int(len(parsed)), "attempts": attempts})
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        _write_selected_output(combined, "omie", "omie_day_ahead_prices_crosscheck", ctx.fetched_at_utc)
        _write_reports("omie", combined, "Selected-download OMIE Spanish cross-check prices.")
        if _decision_for(matrix, "energy_charts") == "USE_NOW_BACKUP":
            ec_frames = []
            for chunk_start, chunk_end in _month_chunks(ctx.start_date, ctx.end_date):
                parsed, attempts = _fetch_energy_charts_prices(ctx, chunk_start, chunk_end, f"crosscheck_{chunk_start}_{chunk_end}")
                if not parsed.empty:
                    ec_frames.append(parsed)
                selected_reports.append({"source": "energy_charts", "purpose": "backup_crosscheck", "chunk_start": chunk_start, "chunk_end": chunk_end, "rows": int(len(parsed)), "attempts": attempts})
            ec_combined = pd.concat(ec_frames, ignore_index=True) if ec_frames else pd.DataFrame()
            _write_selected_output(ec_combined, "energy_charts", "energy_charts_day_ahead_prices_crosscheck", ctx.fetched_at_utc)
            _write_reports("energy_charts", ec_combined, "Selected-download Energy-Charts backup cross-check prices.")

    if _decision_for(matrix, "open_meteo") == "USE_NOW":
        weather_frames = []
        for chunk_start, chunk_end in _month_chunks(ctx.start_date, ctx.end_date):
            parsed, reports = fetch_open_meteo_weighted(ctx, "historical_forecast", chunk_start, chunk_end, f"selected_{chunk_start}_{chunk_end}")
            if not parsed.empty:
                weather_frames.append(parsed)
            selected_reports.append({"source": "open_meteo", "kind": "historical_forecast", "chunk_start": chunk_start, "chunk_end": chunk_end, "rows": int(len(parsed)), "reports": reports[-2:]})
        final_weather, final_reports = fetch_open_meteo_weighted(ctx, "live_forecast", "2026-05-11", "2026-05-11", "selected_final_eval_20260511")
        if not final_weather.empty:
            weather_frames.append(final_weather)
        selected_reports.append({"source": "open_meteo", "kind": "final_eval_forecast", "rows": int(len(final_weather)), "reports": final_reports[-2:]})
        combined_weather = pd.concat(weather_frames, ignore_index=True) if weather_frames else pd.DataFrame()
        _write_selected_output(combined_weather, "open_meteo", "open_meteo_weighted_selected", ctx.fetched_at_utc)
        _write_reports("open_meteo", combined_weather, "Selected-download Open-Meteo weighted weather features.")

    if _decision_for(matrix, "mibgas") == "USE_NOW":
        parsed, attempts = _fetch_mibgas(ctx)
        selected_reports.append({"source": "mibgas", "rows": int(len(parsed)), "attempts": attempts})
        _write_reports("mibgas", parsed, "Selected-download MIBGAS gas proxy.")

    if _decision_for(matrix, "ember") == "USE_LATER_LONG_TERM":
        outcome = audit_ember(ctx)
        selected_reports.append({"source": "ember", "rows": int(len(outcome.parsed)), "note": "long-term sample refresh"})
    if _decision_for(matrix, "eurostat") == "USE_LATER_LONG_TERM":
        outcome = audit_eurostat(ctx)
        selected_reports.append({"source": "eurostat", "rows": int(len(outcome.parsed)), "note": "long-term sample refresh"})

    crosscheck_path = build_price_crosscheck()
    selected_reports.append({"source": "price_crosscheck", "path": str(crosscheck_path)})
    _write_request_log(ctx)
    _write_source_manifest()
    _write_summary_json(ctx, matrix, {"selected_download_reports": selected_reports})
    _print_summary(matrix)
    return matrix


def run_final_refresh(ctx: PipelineContext) -> pd.DataFrame:
    matrix = _load_decision_matrix()
    if matrix.empty:
        matrix = run_audit(ctx)
    refresh_dir = DATA_RAW_DIR / "final_refresh_20260509"
    refresh_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []

    local_start = pd.Timestamp("2026-05-10T00:00:00", tz=BERLIN_TZ).tz_convert("UTC")
    local_end = pd.Timestamp("2026-05-11T00:00:00", tz=BERLIN_TZ).tz_convert("UTC")
    if _decision_for(matrix, "entsoe") == "USE_NOW":
        entsoe_result = fetch_entsoe_range(local_start, local_end, "final_refresh_sunday_20260510", ctx.fetched_at_utc)
        parsed = entsoe_result["parsed"]
        _write_selected_output(parsed, "entsoe", "entsoe_sunday_20260510_final_refresh", ctx.fetched_at_utc, mirror_dir=refresh_dir)
        reports.append({"source": "entsoe", "kind": "sunday_daa", "rows": int(len(parsed)), "method_used": entsoe_result["method_used"]})
    elif _decision_for(matrix, "energy_charts") == "USE_NOW_BACKUP":
        parsed, attempts = _fetch_energy_charts_prices(ctx, "2026-05-10", "2026-05-10", "final_refresh_sunday_20260510", mirror_dir=refresh_dir)
        _write_selected_output(parsed, "energy_charts", "energy_charts_sunday_20260510_final_refresh", ctx.fetched_at_utc, mirror_dir=refresh_dir)
        reports.append({"source": "energy_charts", "kind": "sunday_daa", "rows": int(len(parsed)), "attempts": attempts})

    weather, weather_reports = fetch_open_meteo_weighted(ctx, "live_forecast", "2026-05-11", "2026-05-11", "final_refresh_weather_20260511", mirror_dir=refresh_dir)
    _write_selected_output(weather, "open_meteo", "open_meteo_final_eval_weather_final_refresh", ctx.fetched_at_utc, mirror_dir=refresh_dir)
    reports.append({"source": "open_meteo", "kind": "final_eval_weather", "rows": int(len(weather)), "reports": weather_reports[-2:]})

    if _decision_for(matrix, "mibgas") == "USE_NOW":
        gas, attempts = _fetch_mibgas(ctx, mirror_dir=refresh_dir)
        reports.append({"source": "mibgas", "kind": "latest_gas_proxy", "rows": int(len(gas)), "attempts": attempts})

    _write_request_log(ctx)
    _write_source_manifest()
    _write_summary_json(ctx, matrix, {"final_refresh_reports": reports, "refresh_dir": str(refresh_dir)})
    return matrix


def run_clean_build_validate_after_refresh() -> None:
    from src.features.build_all_features import build_all_features
    from src.preprocessing.clean_fuel import clean_fuel
    from src.preprocessing.clean_long_term import clean_long_term
    from src.preprocessing.clean_prices import clean_prices
    from src.preprocessing.clean_weather import clean_weather

    clean_prices()
    clean_weather()
    clean_fuel()
    clean_long_term()
    build_all_features()
    validate_script = importlib.import_module("src.scripts.05_validate_data")
    validate_script.main()


def run_pipeline(
    mode: str = "audit",
    start_date: str = "2024-01-01",
    end_date: str = "2026-05-09",
    as_of_utc: str | pd.Timestamp = AS_OF_UTC,
    max_test_days: int = 3,
    allow_electricity_maps_final: bool = False,
) -> pd.DataFrame:
    ensure_dirs()
    load_env()
    ctx = PipelineContext(
        mode=mode,
        start_date=start_date,
        end_date=end_date,
        as_of_utc=pd.Timestamp(as_of_utc).tz_convert("UTC") if pd.Timestamp(as_of_utc).tzinfo else pd.Timestamp(as_of_utc, tz="UTC"),
        max_test_days=max_test_days,
        allow_electricity_maps_final=allow_electricity_maps_final,
    )
    if mode == "audit":
        return run_audit(ctx)
    if mode == "selected-download":
        return run_selected_download(ctx)
    if mode == "final-refresh":
        matrix = run_final_refresh(ctx)
        run_clean_build_validate_after_refresh()
        _print_summary(matrix)
        return matrix
    raise ValueError(f"Unsupported mode: {mode}")
