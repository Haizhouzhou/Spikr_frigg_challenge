from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit.inventory_eraa_zip import inventory_eraa_zip
from src.config import DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, METADATA_DIR
from src.data_fetch.api_audit_pipeline import fetch_open_meteo_weighted, run_pipeline
from src.data_fetch.fetch_ember import audit_ember_api
from src.data_fetch.fetch_eurostat import download_selected_eurostat
from src.io_utils import ensure_dirs, utc_now, write_json
from src.preprocessing.clean_fuel import clean_fuel


def _next_date(value: str) -> str:
    return (pd.Timestamp(value).date() + pd.Timedelta(days=1)).isoformat()


def _read_matrix() -> pd.DataFrame:
    path = DATA_RAW_AUDIT_DIR / "source_decision_matrix.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _write_matrix(matrix: pd.DataFrame) -> None:
    path = DATA_RAW_AUDIT_DIR / "source_decision_matrix.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(path, index=False)


def _upsert_decision(matrix: pd.DataFrame, source: str, updates: dict[str, Any]) -> pd.DataFrame:
    if matrix.empty:
        matrix = pd.DataFrame(columns=["source"])
    if "source" not in matrix.columns:
        matrix["source"] = []
    for col in updates:
        if col not in matrix.columns:
            matrix[col] = ""
    if source in set(matrix["source"].astype(str)):
        idx = matrix.index[matrix["source"].astype(str) == source][0]
        for col, value in updates.items():
            matrix.loc[idx, col] = value
    else:
        row = {col: "" for col in matrix.columns}
        row["source"] = source
        row.update(updates)
        matrix = pd.concat([matrix, pd.DataFrame([row])], ignore_index=True)
    return matrix


def _table_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "rows": 0,
        "columns": 0,
        "size_mb": path.stat().st_size / 1024 / 1024 if path.exists() else 0,
        "date_ranges": {},
    }
    if not path.exists():
        return info
    try:
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    except Exception as exc:
        info["error"] = repr(exc)
        return info
    info["rows"] = int(len(df))
    info["columns"] = int(len(df.columns))
    for col in ("timestamp_utc", "available_at_utc", "date", "time_period"):
        if col in df.columns and len(df):
            parsed = pd.to_datetime(df[col], utc=True, errors="coerce")
            if parsed.notna().any():
                info["date_ranges"][col] = {"min": parsed.min().isoformat(), "max": parsed.max().isoformat()}
            else:
                series = df[col].dropna().astype(str)
                if not series.empty:
                    info["date_ranges"][col] = {"min": series.min(), "max": series.max()}
    return info


def write_clean_source_manifest() -> Path:
    clean_files = [
        DATA_DIR / "prices.parquet",
        DATA_DIR / "weather.parquet",
        DATA_DIR / "fuel_features.parquet",
        DATA_DIR / "long_term_ember.parquet",
        DATA_DIR / "long_term_eurostat.parquet",
        DATA_DIR / "long_term_eraa_inputs.parquet",
        DATA_DIR / "long_term_scenario_inputs.parquet",
        DATA_DIR / "entsoe_prices_hourly.parquet",
        DATA_DIR / "feature_store_de_lu.parquet",
        DATA_DIR / "feature_store_es.parquet",
    ]
    rows = []
    for path in clean_files:
        if path.exists():
            info = _table_info(path)
            rows.append(
                {
                    "source": path.stem,
                    "relative_path": str(path.relative_to(DATA_DIR.parent)),
                    "file_name": path.name,
                    "extension": path.suffix,
                    "size_bytes": path.stat().st_size,
                    "rows": info.get("rows", 0),
                    "columns": info.get("columns", 0),
                    "used_by_final_notebook": True,
                }
            )
    out = METADATA_DIR / "source_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def _manual_status() -> dict[str, Any]:
    intake = DATA_RAW_DIR / "manual_downloads"
    mibgas = sorted((DATA_RAW_DIR / "mibgas" / "manual").glob("*.csv"))
    eraa_zips = sorted((DATA_RAW_DIR / "eraa_2025").glob("ERAA_2025_*.zip"))
    eraa_docs = sorted((DATA_RAW_DIR / "eraa_2025" / "docs").glob("*"))
    source_terms = sorted((DATA_RAW_DIR / "manual_downloads" / "source_terms").glob("*"))
    return {
        "intake_files": len([p for p in intake.rglob("*") if p.is_file()]) if intake.exists() else 0,
        "mibgas_manual_files_present": bool(mibgas),
        "mibgas_files": [str(p) for p in mibgas],
        "eraa_manual_zips_present": bool(eraa_zips),
        "eraa_zip_files": [str(p) for p in eraa_zips],
        "eraa_docs_present": bool(eraa_docs),
        "eraa_docs": [str(p) for p in eraa_docs],
        "source_terms_present": bool(source_terms),
        "source_terms": [str(p) for p in source_terms],
    }


def write_manual_download_needed(status: dict[str, Any]) -> Path:
    path = DATA_RAW_AUDIT_DIR / "manual_download_needed.md"
    lines = [
        "# Manual Downloads Status",
        "",
        f"- MIBGAS manual files: {'present' if status['mibgas_manual_files_present'] else 'missing'}",
        f"- ERAA manual files: {'present' if status['eraa_manual_zips_present'] else 'missing'}",
        f"- ERAA docs: {'present' if status['eraa_docs_present'] else 'missing'}",
        f"- Source terms: {'present' if status['source_terms_present'] else 'missing'}",
        "- Eurostat: no manual download needed because the API works.",
        "- OMIE: no manual download needed unless scripted parser fails.",
        "",
    ]
    if not status["source_terms_present"]:
        lines.extend(
            [
                "## Still Useful",
                "",
                "- Source license/terms PDFs or saved HTML pages under `data_raw/manual_downloads/source_terms/`.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_api_access_report(matrix: pd.DataFrame, manual_status: dict[str, Any]) -> Path:
    path = DATA_RAW_AUDIT_DIR / "api_access_report.md"

    def decision(source: str, fallback: str) -> str:
        if matrix.empty or "source" not in matrix.columns or "decision" not in matrix.columns:
            return fallback
        rows = matrix.loc[matrix["source"].astype(str) == source, "decision"]
        return str(rows.iloc[0]) if not rows.empty else fallback

    lines = [
        "# API/source access report",
        "",
        "## Evaluation Sources",
        "",
        "| source | decision | role |",
        "|---|---|---|",
        f"| entsoe | {decision('entsoe', 'USE_NOW')} | primary official DE-LU and ES DAA price source |",
        f"| open_meteo | {decision('open_meteo', 'USE_NOW')} | primary weather source |",
        f"| omie | {decision('omie', 'USE_NOW')} | ES price cross-check/fallback |",
        f"| energy_charts | {decision('energy_charts', 'USE_NOW_BACKUP')} | DE-LU/DE and ES price backup/cross-check |",
        f"| mibgas | {decision('mibgas', 'USE_NOW')} | optional gas/fuel proxy |",
        "",
        "## Long-Term Sources",
        "",
        "| source | decision | role |",
        "|---|---|---|",
        f"| ember | {decision('ember', 'USE_LATER_LONG_TERM')} | generation, demand, capacity, emissions, carbon intensity |",
        f"| eurostat | {decision('eurostat', 'USE_LATER_LONG_TERM')} | long-term public statistics context |",
        f"| eraa_2025 | {decision('eraa_2025', 'USE_LATER_LONG_TERM_MANUAL_PARSE')} | adequacy/scenario context |",
        "",
        "## Manual Sources",
        "",
        f"- MIBGAS manual CSVs: {'present' if manual_status['mibgas_manual_files_present'] else 'missing'}",
        f"- ERAA ZIPs: {'present' if manual_status['eraa_manual_zips_present'] else 'missing'}",
        f"- ERAA docs: {'present' if manual_status['eraa_docs_present'] else 'missing'}",
        f"- Source terms: {'present' if manual_status['source_terms_present'] else 'missing'}",
        "",
        "## Private Benchmark Sources",
        "",
        "- Electricity Maps remains PRIVATE_BENCHMARK_ONLY and is excluded from final model data by default.",
        "",
        "## Failed or Skipped Sources",
        "",
    ]
    failed = matrix.loc[matrix["decision"].astype(str).isin(["SKIP", "MANUAL_NEEDED", "MANUAL_PARSE_FAILED"])] if not matrix.empty and "decision" in matrix else pd.DataFrame()
    if failed.empty:
        lines.append("None blocking.")
    else:
        for row in failed.to_dict(orient="records"):
            lines.append(f"- {row.get('source')}: {row.get('decision')} - {row.get('reason', '')}")
    lines.extend(
        [
            "",
            "## Final Recommended Source Stack",
            "",
            "- DE-LU prices: ENTSO-E.",
            "- ES prices: ENTSO-E, with OMIE as cross-check/fallback.",
            "- Weather: Open-Meteo.",
            "- Fuel proxy: MIBGAS manual data.",
            "- Long-term context: Ember and Eurostat; ERAA inventory/scenario files for manual long-term parsing.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_full_report(matrix: pd.DataFrame, manual_status: dict[str, Any], warnings: list[str]) -> Path:
    files = [
        DATA_DIR / "prices.parquet",
        DATA_DIR / "weather.parquet",
        DATA_DIR / "fuel_features.parquet",
        DATA_DIR / "long_term_ember.parquet",
        DATA_DIR / "long_term_eurostat.parquet",
        DATA_DIR / "long_term_eraa_inputs.parquet",
        DATA_DIR / "long_term_scenario_inputs.parquet",
        DATA_DIR / "feature_store_de_lu.parquet",
        DATA_DIR / "feature_store_es.parquet",
    ]
    payload = {
        "generated_at_utc": utc_now().isoformat(),
        "clean_files": {str(path): _table_info(path) for path in files},
        "source_decisions": matrix.to_dict(orient="records") if not matrix.empty else [],
        "missing_manual_files": {
            "mibgas": not manual_status["mibgas_manual_files_present"],
            "eraa_zips": not manual_status["eraa_manual_zips_present"],
            "eraa_docs": not manual_status["eraa_docs_present"],
            "source_terms": not manual_status["source_terms_present"],
        },
        "manual_status": manual_status,
        "warnings": warnings,
        "data_volume_mb": sum(path.stat().st_size for path in files if path.exists()) / 1024 / 1024,
    }
    return write_json(METADATA_DIR / "full_data_download_report.json", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full selected-source acquisition and audit.")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default="2026-05-07")
    parser.add_argument("--weather-end-date", default="2026-05-09")
    parser.add_argument("--long-term-start-year", type=int, default=2015)
    args = parser.parse_args()
    ensure_dirs()
    warnings: list[str] = []

    run_pipeline(mode="audit", start_date=args.start_date, end_date=args.end_date, max_test_days=3)
    run_pipeline(mode="selected-download", start_date=args.start_date, end_date=args.end_date)

    if pd.Timestamp(args.weather_end_date).date() > pd.Timestamp(args.end_date).date():
        from src.data_fetch.api_audit_pipeline import PipelineContext

        weather_ctx = PipelineContext(
            mode="selected_weather_tail",
            start_date=_next_date(args.end_date),
            end_date=args.weather_end_date,
            as_of_utc=pd.Timestamp("2026-05-09T21:59:00Z"),
            max_test_days=3,
            allow_electricity_maps_final=False,
        )
        fetch_open_meteo_weighted(
            weather_ctx,
            "historical_forecast",
            weather_ctx.start_date,
            weather_ctx.end_date,
            f"selected_weather_tail_{weather_ctx.start_date}_{weather_ctx.end_date}",
        )

    # Ensure the final eval weather snapshot has a dedicated raw folder.
    from src.data_fetch.api_audit_pipeline import PipelineContext

    ctx = PipelineContext(
        mode="final_eval_weather_snapshot",
        start_date=args.start_date,
        end_date=args.end_date,
        as_of_utc=pd.Timestamp("2026-05-09T21:59:00Z"),
        max_test_days=3,
        allow_electricity_maps_final=False,
    )
    final_dir = DATA_RAW_DIR / "open_meteo" / "final_eval_snapshot"
    fetch_open_meteo_weighted(
        ctx,
        "live_forecast",
        "2026-05-11",
        "2026-05-11",
        "final_eval_snapshot_20260511",
        mirror_dir=final_dir,
        mirror_source_subdir=False,
    )

    ember = audit_ember_api()
    eurostat = download_selected_eurostat(start_year=args.long_term_start_year)
    eraa_inventory_path = inventory_eraa_zip()
    fuel_path = clean_fuel()
    manual_status = _manual_status()

    matrix = _read_matrix()
    if Path(fuel_path).exists() and _table_info(Path(fuel_path))["rows"] > 0:
        matrix = _upsert_decision(
            matrix,
            "mibgas",
            {
                "access_test_status": "ok",
                "credential_status": "not_required",
                "method_used": "manual_csv",
                "endpoint_used": "data_raw/mibgas/manual/",
                "auth_method_used": "",
                "variables_available": "regional_gas_proxy",
                "has_available_at_utc": True,
                "final_model_allowed": True,
                "use_for_eval_model": True,
                "use_for_long_term": False,
                "decision": "USE_NOW",
                "reason": "Manual MIBGAS CSV files parsed successfully.",
                "next_action": "Use as optional fuel proxy feature.",
            },
        )
    else:
        matrix = _upsert_decision(matrix, "mibgas", {"decision": "MANUAL_PARSE_FAILED", "reason": "Manual MIBGAS CSV parsing failed."})
        warnings.append("MIBGAS manual CSV parsing failed.")

    eraa_rows = len(pd.read_csv(eraa_inventory_path)) if Path(eraa_inventory_path).exists() else 0
    matrix = _upsert_decision(
        matrix,
        "eraa_2025",
        {
            "access_test_status": "ok" if eraa_rows else "manual_files_missing",
            "credential_status": "not_required",
            "method_used": "manual_zip_inventory",
            "endpoint_used": "data_raw/eraa_2025/",
            "auth_method_used": "",
            "variables_available": "zip_inventory",
            "final_model_allowed": True,
            "use_for_eval_model": False,
            "use_for_long_term": True if eraa_rows else False,
            "decision": "USE_LATER_LONG_TERM_MANUAL_PARSE" if eraa_rows else "MANUAL_NEEDED",
            "reason": "ERAA manual ZIP files inventoried; compact parsing is optional/manual unless a safe table is detected.",
            "next_action": "Use zip inventory to select long-term scenario tables.",
        },
    )
    if ember.get("access", {}).get("ok"):
        matrix = _upsert_decision(
            matrix,
            "ember",
            {
                "access_test_status": "ok",
                "credential_status": "present",
                "method_used": "http-discovery",
                "endpoint_used": ember["access"].get("endpoint_used", ""),
                "auth_method_used": ember["access"].get("auth_method_used", ""),
                "variables_available": "generation,demand,capacity,emissions,carbon_intensity",
                "final_model_allowed": True,
                "use_for_eval_model": False,
                "use_for_long_term": True,
                "decision": "USE_LATER_LONG_TERM",
                "reason": ember["access"].get("reason", "Ember API data downloaded."),
                "next_action": "Use only in long-term/professional context.",
            },
        )
    if eurostat.get("ok"):
        matrix = _upsert_decision(
            matrix,
            "eurostat",
            {
                "access_test_status": "ok",
                "credential_status": "not_required",
                "method_used": "eurostat_rest",
                "endpoint_used": "Eurostat dissemination REST API",
                "auth_method_used": "",
                "variables_available": ",".join(eurostat.get("datasets", [])),
                "final_model_allowed": True,
                "use_for_eval_model": False,
                "use_for_long_term": True,
                "decision": "USE_LATER_LONG_TERM",
                "reason": f"Downloaded {eurostat.get('rows', 0)} Eurostat rows from selected long-term datasets.",
                "next_action": "Use only in long-term context.",
            },
        )

    _write_matrix(matrix)
    write_clean_source_manifest()
    write_manual_download_needed(manual_status)
    write_api_access_report(matrix, manual_status)
    report_path = write_full_report(matrix, manual_status, warnings)
    print({"full_data_download_report": str(report_path), "warnings": warnings})


if __name__ == "__main__":
    main()
