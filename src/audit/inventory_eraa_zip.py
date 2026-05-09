from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_DIR, DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, METADATA_DIR
from src.io_utils import write_parquet_or_csv

ZIP_CATEGORIES = [
    "CommonData",
    "Dashboard_RawData",
    "DemandData",
    "EconomicTechnicalInvestmentParameters",
    "HourlyENSData",
    "NTCs",
    "OtherData",
    "PECDRES",
    "PECDWeather",
]

HUGE_CATEGORIES = {"PECDRES", "PECDWeather"}
STRUCTURED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}
METADATA_TOKENS = ("readme", "metadata", "index", "contents", "mapping", "country", "countries")
GEO_TOKENS = ("de-lu", "delu", "germany", "de00", "de_", "/de", "de-", "spain", "es00", "es_", "/es", "es-")


def infer_category(zip_path: Path, member_file: str = "") -> str:
    text = f"{zip_path.name} {member_file}".lower()
    for category in ZIP_CATEGORIES:
        if category.lower() in text:
            return category
    if zip_path.suffix.lower() in {".pdf", ".txt"}:
        return "docs"
    return "unknown"


def _should_extract(category: str, member_file: str, member_size_mb: float, zip_total_mb: float, extract_huge: bool) -> tuple[bool, str]:
    lower = member_file.lower()
    ext = Path(member_file).suffix.lower()
    if category in HUGE_CATEGORIES and not extract_huge:
        if any(token in lower for token in METADATA_TOKENS) and member_size_mb <= 25:
            return True, "metadata/index member from huge archive"
        return False, f"{category} is huge inventory-only by default"
    if any(token in lower for token in METADATA_TOKENS) and member_size_mb <= 50:
        return True, "metadata/index member"
    if ext in STRUCTURED_EXTENSIONS and zip_total_mb <= 250 and member_size_mb <= 100:
        return True, "small/medium structured member"
    return False, "not selected for extraction"


def _selected_for_cleaning(member_file: str) -> tuple[bool, str]:
    lower = member_file.lower()
    ext = Path(member_file).suffix.lower()
    if ext not in STRUCTURED_EXTENSIONS:
        return False, "not a structured data file"
    if any(token in lower for token in GEO_TOKENS):
        return True, "member name suggests Germany/DE-LU or Spain/ES"
    if any(token in lower for token in ("summary", "scenario", "country", "dashboard")):
        return True, "member name suggests country/scenario summary"
    return False, "geography not inferable from member name"


def _safe_member_path(base: Path, member_name: str) -> Path:
    target = base / member_name
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    if not str(resolved_target).startswith(str(resolved_base)):
        raise ValueError(f"Unsafe zip member path: {member_name}")
    return target


def _try_parse_compact_eraa(extracted_root: Path) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    candidates = [
        path
        for path in extracted_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".csv", ".parquet"} and path.stat().st_size <= 50 * 1024 * 1024
    ]
    for path in candidates[:50]:
        try:
            if path.suffix.lower() == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, sep=None, engine="python", nrows=20000)
        except Exception as exc:
            warnings.append(f"{path}: parse skipped ({exc!r})")
            continue
        if df.empty:
            continue
        lower = {str(col).lower(): col for col in df.columns}
        zone_col = next((lower[key] for key in lower if key in {"zone", "country", "area", "biddingzone", "node"}), None)
        year_col = next((lower[key] for key in lower if key == "year"), None)
        scenario_col = next((lower[key] for key in lower if "scenario" in key), None)
        variable_col = next((lower[key] for key in lower if key in {"variable", "metric", "parameter", "indicator"}), None)
        value_col = next((lower[key] for key in lower if key in {"value", "val"}), None)
        unit_col = next((lower[key] for key in lower if key in {"unit", "units"}), None)
        if not (zone_col and year_col and value_col):
            continue
        work = df.copy()
        geo = work[zone_col].astype(str)
        work = work.loc[geo.str.contains("DE|Germany|ES|Spain|DE-LU", case=False, na=False)].copy()
        if work.empty:
            continue
        for item in work.head(20000).to_dict(orient="records"):
            value = pd.to_numeric(item.get(value_col), errors="coerce")
            if pd.isna(value):
                continue
            rows.append(
                {
                    "zone_or_country": item.get(zone_col),
                    "year": item.get(year_col),
                    "scenario": item.get(scenario_col, "") if scenario_col else "",
                    "variable": item.get(variable_col, Path(path).stem) if variable_col else Path(path).stem,
                    "value": float(value),
                    "unit": item.get(unit_col, "") if unit_col else "",
                    "source_file": str(path),
                    "source_zip": _source_zip_from_path(path),
                }
            )
    return pd.DataFrame(rows), warnings


def _source_zip_from_path(path: Path) -> str:
    parts = list(path.parts)
    if "extracted" in parts:
        idx = parts.index("extracted")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return ""


def inventory_eraa_zip(
    raw_dir: Path | None = None,
    output_path: Path | None = None,
    extract_huge: bool = False,
) -> Path:
    raw_dir = raw_dir or DATA_RAW_DIR / "eraa_2025"
    output_path = output_path or DATA_RAW_AUDIT_DIR / "eraa_2025" / "zip_inventory.csv"
    extract_root = raw_dir / "extracted"
    rows: list[dict[str, Any]] = []
    extracted_files: list[str] = []
    for zip_path in sorted(raw_dir.glob("*.zip")):
        category = infer_category(zip_path)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                infos = zf.infolist()
                zip_total_mb = sum(info.file_size for info in infos) / 1024 / 1024
                for member in infos:
                    ext = Path(member.filename).suffix.lower()
                    selected_cleaning, clean_reason = _selected_for_cleaning(member.filename)
                    selected_extract, extract_reason = _should_extract(
                        category,
                        member.filename,
                        member.file_size / 1024 / 1024,
                        zip_total_mb,
                        extract_huge,
                    )
                    notes = []
                    lower_member = member.filename.lower()
                    if any(token in lower_member for token in GEO_TOKENS):
                        notes.append("possible DE/ES geography")
                    if selected_extract and not member.is_dir():
                        try:
                            target = _safe_member_path(extract_root / zip_path.stem, member.filename)
                            if not target.exists():
                                target.parent.mkdir(parents=True, exist_ok=True)
                                with zf.open(member) as src, target.open("wb") as dst:
                                    dst.write(src.read())
                            extracted_files.append(str(target))
                        except Exception as exc:
                            notes.append(f"extract_failed={exc!r}")
                            selected_extract = False
                    rows.append(
                        {
                            "zip_file": str(zip_path),
                            "member_file": member.filename,
                            "compressed_size_mb": member.compress_size / 1024 / 1024,
                            "uncompressed_size_mb": member.file_size / 1024 / 1024,
                            "extension": ext,
                            "inferred_category": category,
                            "selected_for_extraction": bool(selected_extract),
                            "selected_for_cleaning": bool(selected_cleaning),
                            "reason": f"{extract_reason}; {clean_reason}",
                            "notes": "; ".join(notes),
                        }
                    )
        except zipfile.BadZipFile:
            rows.append(
                {
                    "zip_file": str(zip_path),
                    "member_file": "",
                    "compressed_size_mb": None,
                    "uncompressed_size_mb": None,
                    "extension": "",
                    "inferred_category": category,
                    "selected_for_extraction": False,
                    "selected_for_cleaning": False,
                    "reason": "BadZipFile",
                    "notes": "",
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    inventory = pd.DataFrame(
        rows,
        columns=[
            "zip_file",
            "member_file",
            "compressed_size_mb",
            "uncompressed_size_mb",
            "extension",
            "inferred_category",
            "selected_for_extraction",
            "selected_for_cleaning",
            "reason",
            "notes",
        ],
    )
    inventory.to_csv(output_path, index=False)

    compact, parse_warnings = _try_parse_compact_eraa(extract_root)
    compact_path = None
    if not compact.empty:
        compact_path = write_parquet_or_csv(compact, DATA_DIR / "long_term_eraa_inputs.parquet")
    else:
        payload = {
            "status": "available_but_not_parsed",
            "zip_count": int(len(set(inventory["zip_file"]))) if not inventory.empty else 0,
            "inventory_path": str(output_path),
            "reason": "No compact country/scenario table could be inferred safely from extracted metadata/selected files.",
            "parse_warnings": parse_warnings[:50],
        }
        (METADATA_DIR / "eraa_available_but_not_parsed.json").parent.mkdir(parents=True, exist_ok=True)
        (METADATA_DIR / "eraa_available_but_not_parsed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report_lines = [
        "# ERAA 2025 ZIP Inventory Report",
        "",
        f"- raw_dir: `{raw_dir}`",
        f"- zip_count: {len(set(inventory['zip_file'])) if not inventory.empty else 0}",
        f"- inventory_rows: {len(inventory)}",
        f"- extracted_files: {len(extracted_files)}",
        f"- extract_huge: {extract_huge}",
        f"- long_term_eraa_inputs: `{compact_path}`" if compact_path else "- long_term_eraa_inputs: not created",
        "",
        "## Category Counts",
        "",
    ]
    if inventory.empty:
        report_lines.append("No ZIP files found.")
    else:
        for category, count in inventory["inferred_category"].value_counts().sort_index().items():
            report_lines.append(f"- {category}: {count}")
    report_lines.extend(["", "## Huge Archive Policy", ""])
    pecd_weather = inventory.loc[inventory["inferred_category"] == "PECDWeather"] if not inventory.empty else pd.DataFrame()
    if pecd_weather.empty:
        report_lines.append("PECDWeather archive not found.")
    else:
        extracted_weather = bool(pecd_weather["selected_for_extraction"].any())
        report_lines.append("PECDWeather was extracted selectively." if extracted_weather else "PECDWeather was inventory-only by default.")
    report_lines.extend(["", "## Extracted Files", ""])
    if extracted_files:
        for item in extracted_files[:200]:
            report_lines.append(f"- `{item}`")
        if len(extracted_files) > 200:
            report_lines.append(f"- ... {len(extracted_files) - 200} more")
    else:
        report_lines.append("None.")
    (DATA_RAW_AUDIT_DIR / "eraa_2025" / "zip_inventory_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return output_path


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inventory ERAA 2025 zip files without blindly extracting huge archives.")
    parser.add_argument("--extract-huge", action="store_true")
    args = parser.parse_args()
    print(inventory_eraa_zip(extract_huge=args.extract_huge))


if __name__ == "__main__":
    _main()
