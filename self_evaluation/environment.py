from __future__ import annotations

import json
import os
import platform
import socket
import sys
from pathlib import Path

from self_evaluation.config import GLOBAL_REPORTS_DIR, PROJECT_ROOT
from self_evaluation.io import write_json, write_text


def _slurm_log_context(run_id: str | None) -> dict[str, str | None]:
    if not run_id:
        return {"slurm_job_id": None, "slurm_preflight_hostname": None, "slurm_log_dir": None}
    log_dir = PROJECT_ROOT / "self_evaluation" / "logs" / "slurm" / run_id
    context = {"slurm_job_id": None, "slurm_preflight_hostname": None, "slurm_log_dir": str(log_dir) if log_dir.exists() else None}
    job_id_path = log_dir / "job_id.txt"
    if job_id_path.exists():
        job_id = job_id_path.read_text(encoding="utf-8").strip()
        context["slurm_job_id"] = job_id or None
    preflight_path = log_dir / "preflight.log"
    if preflight_path.exists():
        for line in preflight_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped and context["slurm_preflight_hostname"] is None:
                context["slurm_preflight_hostname"] = stripped
            if stripped.startswith("SLURM_JOB_ID="):
                context["slurm_job_id"] = stripped.split("=", 1)[1] or context["slurm_job_id"]
            if context["slurm_preflight_hostname"] and context["slurm_job_id"]:
                break
    return context


def collect_environment_report(
    command_used: str,
    estimator_backend: str,
    require_lightgbm: bool,
    run_id: str | None = None,
) -> dict[str, object]:
    packages = {}
    for name in ["lightgbm", "sklearn", "pandas", "numpy"]:
        try:
            module = __import__(name)
            packages[name] = {"available": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as exc:
            packages[name] = {"available": False, "version": None, "error": str(exc)}
    venv_path = os.environ.get("VIRTUAL_ENV") or (sys.prefix if sys.prefix != getattr(sys, "base_prefix", sys.prefix) else None)
    expected_venv = PROJECT_ROOT / ".venv_selfeval"
    executable_path = Path(sys.executable)
    prefix_path = Path(sys.prefix)
    venv_active = (
        str(executable_path).startswith(str(expected_venv))
        or str(prefix_path).startswith(str(expected_venv))
        or (venv_path is not None and str(Path(venv_path)).startswith(str(expected_venv)))
    )
    return {
        "run_id": run_id,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "virtualenv_path": venv_path,
        "expected_venv_path": str(expected_venv),
        "venv_selfeval_active": venv_active,
        "lightgbm_available": packages["lightgbm"]["available"],
        "lightgbm_version": packages["lightgbm"]["version"],
        "sklearn_version": packages["sklearn"]["version"],
        "pandas_version": packages["pandas"]["version"],
        "numpy_version": packages["numpy"]["version"],
        "platform": platform.platform(),
        "platform_uname": platform.uname()._asdict(),
        "hostname": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_visible": bool(os.environ.get("CUDA_VISIBLE_DEVICES")),
        "estimator_backend_used": estimator_backend,
        "require_lightgbm": require_lightgbm,
        "command_used": command_used,
        **_slurm_log_context(run_id),
    }


def write_environment_report(
    command_used: str,
    estimator_backend: str,
    require_lightgbm: bool,
    run_id: str | None = None,
    report_dir: Path = GLOBAL_REPORTS_DIR,
) -> dict[str, object]:
    report = collect_environment_report(command_used, estimator_backend, require_lightgbm, run_id=run_id)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "environment_report.json", report)
    lines = [
        "# Environment Report",
        "",
        f"Run id: `{run_id}`",
        f"Python executable: `{report['python_executable']}`",
        f"Python version: `{str(report['python_version']).splitlines()[0]}`",
        f"Virtualenv path: `{report['virtualenv_path']}`",
        f".venv_selfeval active: `{report['venv_selfeval_active']}`",
        f"LightGBM available: `{report['lightgbm_available']}`",
        f"LightGBM version: `{report['lightgbm_version']}`",
        f"sklearn version: `{report['sklearn_version']}`",
        f"pandas version: `{report['pandas_version']}`",
        f"numpy version: `{report['numpy_version']}`",
        f"Platform: `{report['platform']}`",
        f"Hostname: `{report['hostname']}`",
        f"Slurm preflight hostname: `{report['slurm_preflight_hostname']}`",
        f"Slurm job id: `{report['slurm_job_id']}`",
        f"Slurm log dir: `{report['slurm_log_dir']}`",
        f"CUDA visible devices: `{report['cuda_visible_devices']}`",
        f"CUDA visible: `{report['cuda_visible']}`",
        f"Estimator backend used: `{report['estimator_backend_used']}`",
        f"Require LightGBM: `{report['require_lightgbm']}`",
        f"Command used: `{report['command_used']}`",
    ]
    write_text(report_dir / "environment_report.md", "\n".join(lines) + "\n")
    return report
