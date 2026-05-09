from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd

from src.config import DATA_RAW_AUDIT_DIR, DATA_RAW_DIR, METADATA_DIR
from src.io_utils import ensure_dirs


INTAKE_DIR = DATA_RAW_DIR / "manual_downloads"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _classify(path: Path) -> tuple[str, str, Path | None, str]:
    name = path.name
    lower = name.lower()
    suffix = path.suffix.lower()
    if name.startswith("ERAA_2025_") and suffix == ".zip":
        return "eraa_zip", "eraa_2025", DATA_RAW_DIR / "eraa_2025" / name, "ERAA 2025 ZIP archive"
    if ("eraa" in lower or "tyndp" in lower) and suffix in {".pdf", ".txt"}:
        return "eraa_doc", "eraa_2025", DATA_RAW_DIR / "eraa_2025" / "docs" / name, "ERAA/TYNDP documentation"
    if "mibgas" in lower and suffix == ".csv":
        return "mibgas_csv", "mibgas", DATA_RAW_DIR / "mibgas" / "manual" / name, "MIBGAS manual CSV"
    if any(token in lower for token in ("terms", "license", "source", "docs", "documentation")):
        return "source_terms", "source_terms", DATA_RAW_DIR / "manual_downloads" / "source_terms" / name, "source terms/documentation"
    return "unknown", "unknown", None, "unclassified filename pattern"


def ingest_manual_downloads() -> pd.DataFrame:
    ensure_dirs()
    INTAKE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(INTAKE_DIR.rglob("*")):
        if not path.is_file():
            continue
        try:
            source_hash = _sha256(path)
            file_type, inferred_source, destination, reason = _classify(path)
            copied = False
            warning = ""
            if destination is not None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    dest_hash = _sha256(destination)
                    if dest_hash == source_hash:
                        copied = False
                        reason = f"{reason}; identical destination already present"
                    else:
                        warning = "destination exists with different hash; not overwritten"
                else:
                    shutil.copy2(path, destination)
                    copied = True
            rows.append(
                {
                    "source_path": str(path),
                    "destination_path": str(destination) if destination else "",
                    "file_type": file_type,
                    "inferred_source": inferred_source,
                    "size_mb": path.stat().st_size / 1024 / 1024,
                    "sha256": source_hash,
                    "copied": copied,
                    "reason": reason,
                    "warning": warning,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "source_path": str(path),
                    "destination_path": "",
                    "file_type": "error",
                    "inferred_source": "unknown",
                    "size_mb": path.stat().st_size / 1024 / 1024 if path.exists() else 0,
                    "sha256": "",
                    "copied": False,
                    "reason": "ingest failed",
                    "warning": repr(exc),
                }
            )

    manifest = pd.DataFrame(
        rows,
        columns=["source_path", "destination_path", "file_type", "inferred_source", "size_mb", "sha256", "copied", "reason", "warning"],
    )
    audit_dir = DATA_RAW_AUDIT_DIR / "manual_ingest"
    audit_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = audit_dir / "ingest_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    metadata_path = METADATA_DIR / "manual_ingest_manifest.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(metadata_path, index=False)

    unclassified = manifest.loc[manifest["file_type"] == "unknown"]
    lines = [
        "# Manual Download Ingest Report",
        "",
        f"- intake_folder: `{INTAKE_DIR}`",
        f"- files_found: {len(manifest)}",
        f"- files_copied: {int(manifest['copied'].sum()) if not manifest.empty else 0}",
        f"- unclassified_files: {len(unclassified)}",
        "",
        "## Routed Counts",
        "",
    ]
    if manifest.empty:
        lines.append("No files found.")
    else:
        for file_type, count in manifest["file_type"].value_counts().sort_index().items():
            lines.append(f"- {file_type}: {count}")
    lines.extend(["", "## Unclassified Files", ""])
    if unclassified.empty:
        lines.append("None.")
    else:
        for item in unclassified["source_path"].tolist():
            lines.append(f"- `{item}`")
    warnings = manifest.loc[manifest["warning"].astype(str) != ""]
    lines.extend(["", "## Warnings", ""])
    if warnings.empty:
        lines.append("None.")
    else:
        for item in warnings.to_dict(orient="records"):
            lines.append(f"- `{item['source_path']}`: {item['warning']}")
    (audit_dir / "ingest_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Route manual downloads from data_raw/manual_downloads into canonical raw folders.")
    parser.parse_args()
    manifest = ingest_manual_downloads()
    print(
        {
            "files_found": int(len(manifest)),
            "files_copied": int(manifest["copied"].sum()) if not manifest.empty else 0,
            "unclassified": int((manifest["file_type"] == "unknown").sum()) if not manifest.empty else 0,
        }
    )


if __name__ == "__main__":
    main()
