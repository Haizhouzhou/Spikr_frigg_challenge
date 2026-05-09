from __future__ import annotations

import argparse
import logging
from typing import Iterable

import pandas as pd
import requests

from src.config import AS_OF_UTC, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, EVAL_END_UTC, EVAL_START_UTC, WEATHER_POINTS
from src.io_utils import ensure_dirs, save_raw_snapshot, utc_now, write_json, write_parquet_or_csv

LOGGER = logging.getLogger(__name__)

HOURLY_VARIABLES = [
    "temperature_2m",
    "wind_speed_100m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]

LIVE_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PREFERRED_MODEL = "icon_seamless"


def _request_point(
    session: requests.Session,
    url: str,
    point: tuple[str, float, float, float],
    start_date: str,
    end_date: str,
    dataset: str,
    fetched_at_utc: pd.Timestamp,
    timeout: int = 30,
) -> tuple[dict | None, dict]:
    name, lat, lon, _weight = point
    base_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "UTC",
        "start_date": start_date,
        "end_date": end_date,
    }
    attempts = [
        {"params": {**base_params, "models": PREFERRED_MODEL}, "forecast_model": PREFERRED_MODEL},
        {"params": base_params, "forecast_model": "api_default"},
    ]
    errors = []
    for attempt in attempts:
        try:
            response = session.get(url, params=attempt["params"], timeout=timeout)
            if response.status_code >= 400:
                errors.append({"forecast_model": attempt["forecast_model"], "status_code": response.status_code, "text": response.text[:500]})
                continue
            payload = response.json()
            payload["_spikr_metadata"] = {
                "point_name": name,
                "forecast_model_requested": attempt["forecast_model"],
                "dataset": dataset,
                "fetched_at_utc": fetched_at_utc.isoformat(),
            }
            return payload, {
                "ok": True,
                "point_name": name,
                "forecast_model_used": attempt["forecast_model"],
                "fallback_used": attempt["forecast_model"] != PREFERRED_MODEL,
                "status_code": response.status_code,
            }
        except Exception as exc:
            errors.append({"forecast_model": attempt["forecast_model"], "error": repr(exc)})
    return None, {"ok": False, "point_name": name, "errors": errors}


def _payload_to_frame(payload: dict, zone: str, point: tuple[str, float, float, float], fetched_at_utc: pd.Timestamp, report: dict) -> pd.DataFrame:
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    df = pd.DataFrame({"timestamp_utc": pd.to_datetime(times, utc=True)})
    for variable in HOURLY_VARIABLES:
        df[variable] = pd.to_numeric(pd.Series(hourly.get(variable, [pd.NA] * len(df))), errors="coerce")
    point_name, _lat, _lon, weight = point
    df["zone"] = zone
    df["point_name"] = point_name
    df["point_weight"] = weight
    df["forecast_model"] = report.get("forecast_model_used", "unknown")
    df["forecast_run_utc"] = payload.get("forecast_run_utc") or fetched_at_utc.isoformat()
    df["fetched_at_utc"] = fetched_at_utc
    df["available_at_utc"] = fetched_at_utc
    return df


def _weighted_aggregate(point_frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    frames = [frame for frame in point_frames if not frame.empty]
    if not frames:
        columns = ["zone", "timestamp_utc", *HOURLY_VARIABLES, "forecast_model", "forecast_run_utc", "fetched_at_utc", "available_at_utc"]
        return pd.DataFrame(columns=columns)
    points = pd.concat(frames, ignore_index=True)
    weighted = points.copy()
    for variable in HOURLY_VARIABLES:
        weighted[variable] = weighted[variable] * weighted["point_weight"]
    agg_kwargs = {variable: (variable, "sum") for variable in HOURLY_VARIABLES}
    agg_kwargs.update(
        {
            "forecast_model": ("forecast_model", lambda x: ",".join(sorted(set(map(str, x))))),
            "forecast_run_utc": ("forecast_run_utc", "max"),
            "fetched_at_utc": ("fetched_at_utc", "max"),
            "available_at_utc": ("available_at_utc", "max"),
            "point_count": ("point_name", "nunique"),
        }
    )
    agg = weighted.groupby(["zone", "timestamp_utc"], as_index=False).agg(**agg_kwargs)
    return agg


def fetch_open_meteo(kind: str, start: pd.Timestamp = EVAL_START_UTC, end: pd.Timestamp = EVAL_END_UTC) -> dict:
    ensure_dirs()
    fetched_at_utc = utc_now()
    url = LIVE_URL if kind == "live_forecast" else HISTORICAL_FORECAST_URL
    dataset = f"open_meteo_{kind}"
    session = requests.Session()
    start_date = pd.Timestamp(start).tz_convert("UTC").date().isoformat()
    end_date = pd.Timestamp(end).tz_convert("UTC").date().isoformat()

    reports = []
    point_frames = []
    for zone, points in WEATHER_POINTS.items():
        for point in points:
            payload, report = _request_point(session, url, point, start_date, end_date, dataset, fetched_at_utc)
            report.update({"zone": zone, "kind": kind})
            reports.append(report)
            if payload is not None:
                save_raw_snapshot(payload, "open_meteo", f"{dataset}_{zone}_{point[0]}", fetched_at_utc)
                point_frames.append(_payload_to_frame(payload, zone, point, fetched_at_utc, report))

    agg = _weighted_aggregate(point_frames)
    out_path = write_parquet_or_csv(agg, DATA_RAW_DIR / "open_meteo" / f"{dataset}_weighted__fetched_{fetched_at_utc.strftime('%Y%m%dT%H%M%SZ')}.csv")
    audit = {
        "source": "open_meteo",
        "kind": kind,
        "url": url,
        "start_date": start_date,
        "end_date": end_date,
        "fetched_at_utc": fetched_at_utc.isoformat(),
        "as_of_utc": AS_OF_UTC.isoformat(),
        "rows": int(len(agg)),
        "output_path": str(out_path),
        "reports": reports,
    }
    write_json(DATA_RAW_AUDIT_DIR / "open_meteo" / f"{dataset}_fetch_report.json", audit)
    return audit


def fetch_live_forecast() -> dict:
    return fetch_open_meteo("live_forecast", EVAL_START_UTC, EVAL_END_UTC)


def fetch_historical_forecast(start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> dict:
    start = start or pd.Timestamp("2026-05-01T00:00:00Z")
    end = end or AS_OF_UTC.floor("D")
    return fetch_open_meteo("historical_forecast", start, end)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Open-Meteo frozen snapshots.")
    parser.add_argument("--kind", choices=["live_forecast", "historical_forecast", "both"], default="both")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.kind in {"live_forecast", "both"}:
        print(fetch_live_forecast())
    if args.kind in {"historical_forecast", "both"}:
        print(fetch_historical_forecast())


if __name__ == "__main__":
    _main()
