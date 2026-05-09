from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.audit.audit_utils import find_time_columns, read_table_best_effort, write_yaml
from src.config import DATA_RAW_AUDIT_DIR


def audit_file(raw_file: Path, output_dir: Path | None = None) -> dict:
    raw_file = Path(raw_file)
    output_dir = output_dir or DATA_RAW_AUDIT_DIR / raw_file.parent.name / raw_file.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = read_table_best_effort(raw_file)
        ok = True
        error = None
    except Exception as exc:
        df = pd.DataFrame()
        ok = False
        error = repr(exc)

    schema_lines = [f"# Schema report: {raw_file.name}", ""]
    if ok:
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
    else:
        schema_lines.append(f"- error: `{error}`")
    schema_path = output_dir / "schema_report.md"
    schema_path.write_text("\n".join(schema_lines) + "\n", encoding="utf-8")

    coverage_rows = []
    if ok:
        for col in find_time_columns(df):
            parsed = pd.to_datetime(df[col], utc=True, errors="coerce")
            coverage_rows.append(
                {
                    "column": col,
                    "parsed_non_null": int(parsed.notna().sum()),
                    "min_utc": parsed.min().isoformat() if parsed.notna().any() else None,
                    "max_utc": parsed.max().isoformat() if parsed.notna().any() else None,
                }
            )
    coverage_path = output_dir / "coverage_report.csv"
    pd.DataFrame(coverage_rows, columns=["column", "parsed_non_null", "min_utc", "max_utc"]).to_csv(coverage_path, index=False)

    if ok and len(df.columns):
        missing = pd.DataFrame(
            {
                "column": df.columns,
                "missing_count": [int(df[col].isna().sum()) for col in df.columns],
                "missing_fraction": [float(df[col].isna().mean()) for col in df.columns],
            }
        )
    else:
        missing = pd.DataFrame(columns=["column", "missing_count", "missing_fraction"])
    missing_path = output_dir / "missingness_report.csv"
    missing.to_csv(missing_path, index=False)

    source_card = {
        "raw_file": str(raw_file),
        "ok": ok,
        "error": error,
        "schema_report": str(schema_path),
        "coverage_report": str(coverage_path),
        "missingness_report": str(missing_path),
        "rows": int(len(df)),
        "columns": list(map(str, df.columns)),
    }
    card_path = write_yaml(output_dir / "source_card.yaml", source_card)
    source_card["source_card"] = str(card_path)
    return source_card


def _main() -> None:
    parser = argparse.ArgumentParser(description="Audit one raw snapshot file.")
    parser.add_argument("raw_file", type=Path)
    args = parser.parse_args()
    print(audit_file(args.raw_file))


if __name__ == "__main__":
    _main()

