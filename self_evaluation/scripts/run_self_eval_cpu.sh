#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
ROOT_DIR="/home/haizhe/Electricity_Price/Spikr"
LOG_DIR="$ROOT_DIR/self_evaluation/logs/slurm/$RUN_ID"
mkdir -p "$LOG_DIR"

cd "$ROOT_DIR"
source .venv_selfeval/bin/activate
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

echo "${SLURM_JOB_ID:-}" > "$LOG_DIR/job_id.txt"
bash self_evaluation/scripts/slurm_preflight.sh 2>&1 | tee "$LOG_DIR/preflight.log"

python - <<'PY' 2>&1 | tee "$LOG_DIR/lightgbm_import.log"
import lightgbm as lgb
print("lightgbm", lgb.__version__)
PY

python -m self_evaluation.scripts.07_run_full_self_evaluation \
  --run-id "$RUN_ID" \
  --weather-mode both \
  --require-lightgbm \
  --resume 2>&1 | tee "$LOG_DIR/self_eval.log"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  sacct -j "$SLURM_JOB_ID" --format=JobID,State,Elapsed,ExitCode,ReqTRES,AllocTRES,MaxRSS,AveCPU,CPUTimeRAW > "$LOG_DIR/${SLURM_JOB_ID}_sacct.txt" || true
  if command -v seff >/dev/null 2>&1; then
    seff "$SLURM_JOB_ID" > "$LOG_DIR/${SLURM_JOB_ID}_seff.txt" || true
  else
    echo "seff unavailable on this node" > "$LOG_DIR/${SLURM_JOB_ID}_seff.txt"
  fi
fi
