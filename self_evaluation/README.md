# Self-Evaluation Suite

This package runs isolated historical self-evaluation from existing `data/` matrices. It does not call live APIs and writes artifacts only under `self_evaluation/`.

Smoke command chain:

```bash
python -m self_evaluation.scripts.01_select_eval_windows --smoke
python -m self_evaluation.scripts.02_build_fold_datasets --smoke --weather-mode both
python -m self_evaluation.scripts.03_run_baselines --smoke
python -m self_evaluation.scripts.04_run_retrain_selected_models --smoke
python -m self_evaluation.scripts.05_score_and_report --smoke
python -m self_evaluation.scripts.06_generate_model_sheet_tables
pytest -q self_evaluation/tests
```

Full run command to execute only with approval:

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
~/bin/claim_best_immediate_resource.sh --mode cpu \
  "cd /home/haizhe/Electricity_Price/Spikr && RUN_ID=$RUN_ID bash self_evaluation/scripts/run_self_eval_cpu.sh"
```
