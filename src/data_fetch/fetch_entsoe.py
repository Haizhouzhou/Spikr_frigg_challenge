from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.audit.audit_utils import write_yaml
from src.config import AS_OF_UTC, DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR
from src.io_utils import ensure_dirs, load_env, utc_now, write_json, write_parquet_or_csv

BASE_URL = "https://web-api.tp.entsoe.eu/api"
BRUSSELS_TZ = ZoneInfo("Europe/Brussels")

COUNTRY_CODES = {"DE-LU": "DE_LU", "ES": "ES"}
ZONE_EICS = {"DE-LU": "10Y1001A1001A82H", "ES": "10YES-REE------0"}

PRICE_COLUMNS = [
    "zone",
    "timestamp_utc",
    "price_eur_mwh",
    "source",
    "method",
    "available_at_utc",
    "resolution_original",
    "aggregated_from_15min_flag",
    "quarter_hour_count",
]


def _stamp(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def _redact(value: Any) -> Any:
    token = os.getenv("ENTSOE_API_KEY")
    if isinstance(value, str):
        return value.replace(token, "<redacted>") if token else value
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if str(key).lower() in {"securitytoken", "token", "api_key", "apikey", "key"}:
                out[key] = "<redacted>"
            else:
                out[key] = _redact(item)
        return out
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _save_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_redact(text), encoding="utf-8")
    return path


def _availability_for_day_ahead(timestamp_utc: Any) -> pd.Timestamp:
    ts = pd.Timestamp(timestamp_utc).tz_convert("UTC")
    local_delivery_date = ts.tz_convert(BRUSSELS_TZ).date()
    publication_local = (
        pd.Timestamp(local_delivery_date, tz=BRUSSELS_TZ)
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=12, minutes=30)
    )
    return publication_local.tz_convert("UTC")


def _infer_resolution(timestamps: pd.Series) -> str:
    parsed = pd.to_datetime(timestamps, utc=True, errors="coerce").dropna().sort_values()
    diffs = parsed.diff().dropna()
    if diffs.empty:
        return "unknown"
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(minutes=15):
        return "15min"
    if min_diff <= pd.Timedelta(hours=1):
        return "hourly"
    return str(min_diff)


def _hourly_prices(rows: pd.DataFrame, method: str) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    out = rows.copy()
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True, errors="coerce")
    out["price_eur_mwh"] = pd.to_numeric(out["price_eur_mwh"], errors="coerce")
    out = out.dropna(subset=["zone", "timestamp_utc", "price_eur_mwh"])
    if out.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)

    frames = []
    for zone, zone_df in out.groupby("zone", dropna=False):
        resolution = _infer_resolution(zone_df["timestamp_utc"])
        work = zone_df.copy()
        work["hour_utc"] = work["timestamp_utc"].dt.floor("h")
        if resolution == "15min":
            hourly = (
                work.groupby(["zone", "hour_utc"], as_index=False)
                .agg(
                    price_eur_mwh=("price_eur_mwh", "mean"),
                    quarter_hour_count=("price_eur_mwh", "count"),
                    available_at_utc=("available_at_utc", "max"),
                )
                .rename(columns={"hour_utc": "timestamp_utc"})
            )
            hourly["aggregated_from_15min_flag"] = True
            hourly["resolution_original"] = "15min"
        else:
            hourly = (
                work.sort_values(["timestamp_utc"])
                .drop_duplicates(["zone", "hour_utc"], keep="last")
            )
            hourly["timestamp_utc"] = hourly["hour_utc"]
            hourly = hourly[["zone", "timestamp_utc", "price_eur_mwh", "available_at_utc"]]
            hourly["quarter_hour_count"] = 1
            hourly["aggregated_from_15min_flag"] = False
            hourly["resolution_original"] = resolution
        hourly["source"] = "entsoe"
        hourly["method"] = method
        frames.append(hourly)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRICE_COLUMNS)
    for col in PRICE_COLUMNS:
        if col not in result.columns:
            result[col] = pd.NA
    return result[PRICE_COLUMNS].sort_values(["zone", "timestamp_utc"]).reset_index(drop=True)


def _series_to_price_frame(values: pd.Series | pd.DataFrame, zone: str, method: str) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        if values.empty:
            return pd.DataFrame(columns=PRICE_COLUMNS)
        if values.shape[1] == 1:
            series = values.iloc[:, 0]
        else:
            numeric_cols = [col for col in values.columns if pd.api.types.is_numeric_dtype(values[col])]
            series = values[numeric_cols[0]] if numeric_cols else values.iloc[:, 0]
    else:
        series = values
    if series is None or len(series) == 0:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    index = pd.DatetimeIndex(series.index)
    if index.tz is None:
        index = index.tz_localize(BRUSSELS_TZ)
    timestamp_utc = index.tz_convert("UTC")
    rows = pd.DataFrame(
        {
            "zone": zone,
            "timestamp_utc": timestamp_utc,
            "price_eur_mwh": pd.to_numeric(series.to_numpy(), errors="coerce"),
        }
    )
    rows["available_at_utc"] = rows["timestamp_utc"].map(_availability_for_day_ahead)
    return _hourly_prices(rows, method)


def fetch_entsoe_py_range(
    start: pd.Timestamp,
    end: pd.Timestamp,
    fetched_at_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    fetched_at_utc = fetched_at_utc or utc_now()
    token = os.getenv("ENTSOE_API_KEY")
    attempts: list[dict[str, Any]] = []
    if not token:
        return pd.DataFrame(columns=PRICE_COLUMNS), [{"method": "entsoe-py", "ok": False, "error": "ENTSOE_API_KEY missing"}]
    try:
        from entsoe import EntsoePandasClient
    except Exception as exc:
        return pd.DataFrame(columns=PRICE_COLUMNS), [{"method": "entsoe-py", "ok": False, "error": f"import failed: {exc!r}"}]

    client = EntsoePandasClient(api_key=token)
    start_bxl = pd.Timestamp(start).tz_convert(BRUSSELS_TZ)
    end_bxl = pd.Timestamp(end).tz_convert(BRUSSELS_TZ)
    frames = []
    for zone, country_code in COUNTRY_CODES.items():
        attempt: dict[str, Any] = {
            "zone": zone,
            "country_code": country_code,
            "method": "entsoe-py",
            "start": start_bxl.isoformat(),
            "end": end_bxl.isoformat(),
            "ok": False,
        }
        try:
            values = client.query_day_ahead_prices(country_code, start=start_bxl, end=end_bxl)
            parsed = _series_to_price_frame(values, zone, "entsoe-py")
            attempt["rows"] = int(len(parsed))
            if not parsed.empty:
                frames.append(parsed)
                attempt["ok"] = True
        except Exception as exc:
            attempt["error"] = repr(exc)
        attempts.append(attempt)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRICE_COLUMNS)), attempts


def _iso_duration_to_timedelta(value: str | None) -> pd.Timedelta:
    if value == "PT15M":
        return pd.Timedelta(minutes=15)
    if value == "PT30M":
        return pd.Timedelta(minutes=30)
    if value == "PT60M" or value == "PT1H" or not value:
        return pd.Timedelta(hours=1)
    try:
        return pd.Timedelta(value)
    except Exception:
        return pd.Timedelta(hours=1)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first_child_text(element: ET.Element, name: str) -> str | None:
    for child in element.iter():
        if _strip_ns(child.tag) == name:
            return child.text
    return None


def _extract_entsoe_message(xml_text: str) -> str:
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except Exception:
        return xml_text[:300]
    messages = []
    for node in root.iter():
        name = _strip_ns(node.tag)
        if name in {"code", "text"} and node.text:
            messages.append(node.text.strip())
    return " | ".join(messages[:8])


def parse_entsoe_xml(xml_text: str, zone: str, method: str = "raw-xml") -> pd.DataFrame:
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except Exception:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    rows = []
    for time_series in [node for node in root.iter() if _strip_ns(node.tag) == "TimeSeries"]:
        for period in [node for node in time_series if _strip_ns(node.tag) == "Period"]:
            start_text = None
            resolution_text = "PT60M"
            for child in period:
                child_name = _strip_ns(child.tag)
                if child_name == "timeInterval":
                    start_text = _first_child_text(child, "start")
                elif child_name == "resolution":
                    resolution_text = child.text or "PT60M"
            if not start_text:
                continue
            start = pd.Timestamp(start_text).tz_convert("UTC")
            step = _iso_duration_to_timedelta(resolution_text)
            for point in [node for node in period if _strip_ns(node.tag) == "Point"]:
                position_text = _first_child_text(point, "position")
                price_text = _first_child_text(point, "price.amount")
                if position_text is None or price_text is None:
                    continue
                timestamp = start + (int(position_text) - 1) * step
                rows.append(
                    {
                        "zone": zone,
                        "timestamp_utc": timestamp,
                        "price_eur_mwh": pd.to_numeric(price_text, errors="coerce"),
                        "available_at_utc": _availability_for_day_ahead(timestamp),
                    }
                )
    return _hourly_prices(pd.DataFrame(rows), method)


def fetch_raw_xml_range(
    start: pd.Timestamp,
    end: pd.Timestamp,
    dataset_prefix: str,
    fetched_at_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    fetched_at_utc = fetched_at_utc or utc_now()
    token = os.getenv("ENTSOE_API_KEY")
    attempts: list[dict[str, Any]] = []
    if not token:
        return pd.DataFrame(columns=PRICE_COLUMNS), [{"method": "raw-xml", "ok": False, "error": "ENTSOE_API_KEY missing"}]

    session = requests.Session()
    raw_dir = DATA_RAW_DIR / "entsoe" / "raw_xml"
    frames = []
    for zone, eic in ZONE_EICS.items():
        params = {
            "securityToken": token,
            "documentType": "A44",
            "in_Domain": eic,
            "out_Domain": eic,
            "periodStart": pd.Timestamp(start).tz_convert("UTC").strftime("%Y%m%d%H%M"),
            "periodEnd": pd.Timestamp(end).tz_convert("UTC").strftime("%Y%m%d%H%M"),
        }
        safe_params = {key: ("<redacted>" if key == "securityToken" else value) for key, value in params.items()}
        attempt: dict[str, Any] = {"zone": zone, "method": "raw-xml", "params": safe_params, "ok": False}
        try:
            response = session.get(BASE_URL, params=params, timeout=60)
            attempt.update({"status_code": response.status_code, "response_bytes": len(response.content), "endpoint": BASE_URL})
            xml_path = raw_dir / f"{_safe_name(dataset_prefix)}_{zone}__fetched_{_stamp(fetched_at_utc)}.xml"
            _save_text(xml_path, response.text)
            attempt["raw_xml_path"] = str(xml_path)
            if response.status_code < 400:
                parsed = parse_entsoe_xml(response.text, zone, "raw-xml")
                attempt["rows"] = int(len(parsed))
                if not parsed.empty:
                    frames.append(parsed)
                    attempt["ok"] = True
                else:
                    attempt["message"] = _extract_entsoe_message(response.text)
            else:
                attempt["message"] = _extract_entsoe_message(response.text)
        except Exception as exc:
            attempt["error"] = repr(exc)
        attempts.append(attempt)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRICE_COLUMNS)), attempts


def fetch_entsoe_range(
    start: pd.Timestamp,
    end: pd.Timestamp,
    dataset_prefix: str,
    fetched_at_utc: pd.Timestamp | None = None,
    prefer_entsoe_py: bool = True,
) -> dict[str, Any]:
    ensure_dirs()
    load_env()
    fetched_at_utc = fetched_at_utc or utc_now()
    entsoe_py = pd.DataFrame(columns=PRICE_COLUMNS)
    entsoe_py_attempts: list[dict[str, Any]] = []
    if prefer_entsoe_py:
        entsoe_py, entsoe_py_attempts = fetch_entsoe_py_range(start, end, fetched_at_utc)
    zones_py = set(entsoe_py["zone"].dropna()) if not entsoe_py.empty else set()
    if zones_py == set(COUNTRY_CODES):
        parsed = entsoe_py
        method_used = "entsoe-py"
        raw_xml_attempts: list[dict[str, Any]] = []
    else:
        raw_xml, raw_xml_attempts = fetch_raw_xml_range(start, end, dataset_prefix, fetched_at_utc)
        zones_raw = set(raw_xml["zone"].dropna()) if not raw_xml.empty else set()
        if len(zones_raw) >= len(zones_py):
            parsed = raw_xml
            method_used = "raw-xml" if not raw_xml.empty else "none"
        else:
            parsed = entsoe_py
            method_used = "entsoe-py" if not entsoe_py.empty else "none"
    parsed = parsed.copy()
    if not parsed.empty:
        parsed_path = write_parquet_or_csv(
            parsed,
            DATA_RAW_DIR / "entsoe" / f"{_safe_name(dataset_prefix)}_prices_hourly__fetched_{_stamp(fetched_at_utc)}.csv",
        )
    else:
        parsed_path = None
    return {
        "source": "entsoe",
        "ok": not parsed.empty,
        "parsed": parsed,
        "parsed_path": str(parsed_path) if parsed_path else None,
        "method_used": method_used,
        "endpoint_used": BASE_URL if method_used == "raw-xml" else "EntsoePandasClient.query_day_ahead_prices",
        "entsoe_py_attempts": entsoe_py_attempts,
        "raw_xml_attempts": raw_xml_attempts,
        "fetched_at_utc": fetched_at_utc.isoformat(),
    }


def _write_reports(df: pd.DataFrame) -> dict[str, str]:
    audit_dir = DATA_RAW_AUDIT_DIR / "entsoe"
    audit_dir.mkdir(parents=True, exist_ok=True)
    schema_path = audit_dir / "schema_report.md"
    lines = ["# Schema report: entsoe", "", f"- rows: {len(df)}", f"- columns: {len(df.columns)}", "", "| column | dtype | non_null |", "|---|---:|---:|"]
    for col in df.columns:
        lines.append(f"| {col} | {df[col].dtype} | {int(df[col].notna().sum())} |")
    schema_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    coverage_rows = []
    if not df.empty:
        for zone, group in df.groupby("zone"):
            ts = pd.to_datetime(group["timestamp_utc"], utc=True, errors="coerce")
            coverage_rows.append(
                {
                    "source": "entsoe",
                    "zone": zone,
                    "rows": int(len(group)),
                    "min_timestamp_utc": ts.min().isoformat() if ts.notna().any() else "",
                    "max_timestamp_utc": ts.max().isoformat() if ts.notna().any() else "",
                    "time_resolution": ",".join(sorted(set(map(str, group["resolution_original"].dropna())))),
                }
            )
    coverage_path = audit_dir / "coverage_report.csv"
    pd.DataFrame(coverage_rows, columns=["source", "zone", "rows", "min_timestamp_utc", "max_timestamp_utc", "time_resolution"]).to_csv(coverage_path, index=False)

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


def audit_entsoe_prices(fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    ensure_dirs()
    load_env()
    fetched_at_utc = fetched_at_utc or utc_now()
    token = os.getenv("ENTSOE_API_KEY")
    if not token:
        parsed = pd.DataFrame(columns=PRICE_COLUMNS)
        access = {
            "source": "entsoe",
            "ok": False,
            "credential_status": "missing",
            "reason": "ENTSOE_API_KEY missing",
            "fetched_at_utc": fetched_at_utc.isoformat(),
        }
        reports = _write_reports(parsed)
        write_json(DATA_RAW_AUDIT_DIR / "entsoe" / "access_test.json", access)
        return {"parsed": parsed, "access": access, "reports": reports}

    start = pd.Timestamp("2026-05-04", tz=BRUSSELS_TZ)
    end = pd.Timestamp("2026-05-07", tz=BRUSSELS_TZ)
    result = fetch_entsoe_range(start, end, "audit_20260504_20260507", fetched_at_utc)
    parsed = result["parsed"]
    zones = set(parsed["zone"].dropna()) if not parsed.empty else set()
    entsoe_py_ok = {item.get("zone") for item in result["entsoe_py_attempts"] if item.get("ok")}
    raw_xml_ok = {item.get("zone") for item in result["raw_xml_attempts"] if item.get("ok")}
    if zones == set(COUNTRY_CODES):
        decision = "USE_NOW"
        reason = "entsoe-py works for both DE-LU and ES prices" if result["method_used"] == "entsoe-py" else "raw XML fallback works for both DE-LU and ES prices"
        use_for_eval = True
    elif zones:
        decision = "USE_NOW_BACKUP"
        reason = f"ENTSO-E works for only these zones: {', '.join(sorted(zones))}"
        use_for_eval = True
    else:
        decision = "SKIP"
        messages = []
        for attempt in result["entsoe_py_attempts"] + result["raw_xml_attempts"]:
            messages.append(str(attempt.get("error") or attempt.get("message") or attempt.get("status_code") or "unknown failure"))
        reason = "ENTSO-E did not return parseable prices: " + " | ".join(messages[:6])
        use_for_eval = False

    reports = _write_reports(parsed)
    access = {
        "source": "entsoe",
        "ok": not parsed.empty,
        "credential_status": "present",
        "method_used": result["method_used"],
        "endpoint_used": result["endpoint_used"],
        "auth_method_used": "securityToken query parameter",
        "entsoe_py_worked_zones": sorted(entsoe_py_ok),
        "raw_xml_worked_zones": sorted(raw_xml_ok),
        "entsoe_py_attempts": result["entsoe_py_attempts"],
        "raw_xml_attempts": result["raw_xml_attempts"],
        "parsed_path": result["parsed_path"],
        "rows_sampled": int(len(parsed)),
        "decision": decision,
        "reason": reason,
        "fetched_at_utc": fetched_at_utc.isoformat(),
        "original_timezone_for_entsoe_py": "Europe/Brussels",
    }
    write_json(DATA_RAW_AUDIT_DIR / "entsoe" / "access_test.json", access)
    card = {
        "source": "entsoe",
        "default_decision": decision,
        "final_model_allowed": True,
        "use_for_eval_model": use_for_eval,
        "credential_env": "ENTSOE_API_KEY",
        "method_used": result["method_used"],
        "endpoint_used": result["endpoint_used"],
        "license_risk": "medium",
        "leakage_risk": "medium",
        "reports": reports,
        "reason": reason,
    }
    write_yaml(DATA_RAW_AUDIT_DIR / "source_cards" / "entsoe.yaml", card)
    return {"parsed": parsed, "access": access, "reports": reports, "source_card": card}


def download_entsoe_selected(start_date: str, end_date: str, fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    ensure_dirs()
    load_env()
    fetched_at_utc = fetched_at_utc or utc_now()
    frames = []
    chunk_reports = []
    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()
    cursor = pd.Timestamp(start.replace(day=1), tz=BRUSSELS_TZ)
    while cursor.date() <= end:
        month_start = max(pd.Timestamp(start, tz=BRUSSELS_TZ), cursor)
        next_month = cursor + pd.offsets.MonthBegin(1)
        month_end_date = min(end, (next_month - pd.Timedelta(days=1)).date())
        month_end_exclusive = pd.Timestamp(month_end_date, tz=BRUSSELS_TZ) + pd.Timedelta(days=1)
        result = fetch_entsoe_range(month_start, month_end_exclusive, f"selected_{month_start.date()}_{month_end_date}", fetched_at_utc)
        parsed = result["parsed"]
        if not parsed.empty:
            frames.append(parsed)
        chunk_reports.append(
            {
                "chunk_start": month_start.date().isoformat(),
                "chunk_end": month_end_date.isoformat(),
                "rows": int(len(parsed)),
                "method_used": result["method_used"],
                "endpoint_used": result["endpoint_used"],
                "parsed_path": result["parsed_path"],
            }
        )
        cursor = next_month
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRICE_COLUMNS)
    if not combined.empty:
        combined = combined.sort_values(["zone", "timestamp_utc", "method"]).drop_duplicates(["zone", "timestamp_utc"], keep="last")
    raw_path = write_parquet_or_csv(combined, DATA_RAW_DIR / "entsoe" / f"entsoe_day_ahead_prices_selected__fetched_{_stamp(fetched_at_utc)}.csv")
    data_path = write_parquet_or_csv(combined, DATA_DIR / "entsoe_prices_hourly.parquet")
    _write_reports(combined)
    return {
        "source": "entsoe",
        "ok": not combined.empty,
        "rows": int(len(combined)),
        "rows_by_zone": combined.groupby("zone").size().to_dict() if not combined.empty else {},
        "raw_path": str(raw_path),
        "data_path": str(data_path),
        "chunk_reports": chunk_reports,
        "fetched_at_utc": fetched_at_utc.isoformat(),
    }


def fetch_entsoe() -> dict[str, Any]:
    return audit_entsoe_prices()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Audit or download ENTSO-E day-ahead prices.")
    parser.add_argument("--mode", choices=["audit", "selected-download"], default="audit")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default="2026-05-07")
    args = parser.parse_args()
    if args.mode == "audit":
        result = audit_entsoe_prices()
    else:
        result = download_entsoe_selected(args.start_date, args.end_date)
    printable = {key: value for key, value in result.items() if key != "parsed"}
    print(printable)


if __name__ == "__main__":
    _main()
