# Final Refresh Protocol

Status: not run in this implementation pass. The current final package uses the latest validated offline data already present under `data/`.

Run this protocol on Saturday before the deadline only if there is enough time to validate and preserve the current best package first.

```bash
cd /home/haizhe/Electricity_Price/Spikr
cp outputs/final/Spikr_predictions.csv outputs/final/Spikr_predictions.pre_refresh_backup.csv
cp outputs/final/Spikr_submission.zip outputs/final/Spikr_submission.pre_refresh_backup.zip

python -m src.scripts.06_api_audit_and_snapshot --mode final-refresh --as-of-utc 2026-05-09T21:59:00Z
python -m src.scripts.03_clean_selected_sources
python -m src.scripts.04_build_feature_store
python -m src.scripts.05_validate_data
python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.18_train_lgbm_qsweep
python -m src.scripts.19_select_final_model
python -m src.scripts.21_predict_eval_window
python -m src.scripts.23_build_submission_package
python -m src.scripts.validate_submission outputs/final/Spikr_predictions.csv --timestamp-mode statement_cest
```

Safety rules:

- Run heavy rebuild/training steps through `~/bin/claim_best_immediate_resource.sh --mode cpu` with immediate allocation.
- If final refresh fails at any point, keep and submit `outputs/final/Spikr_submission.pre_refresh_backup.zip`.
- Do not delete previous best predictions.
- Do not include Electricity Maps, `.env`, tokens, or `data_raw/` in the final data package.
- Re-run notebook execution and unzip validation before replacing the backup as the best package.
