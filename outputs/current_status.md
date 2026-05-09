# Current Status

- Job id: 2779674
- Command: full pipeline run through `~/bin/claim_best_immediate_resource.sh --mode cpu`
- Working directory: `/home/haizhe/Electricity_Price/Spikr`
- Requested resources: teaching partition, account `mlnlp2.pilot.s3it.uzh`, 64 CPUs, 256G memory, 4 hours, immediate allocation.
- Final state: completed successfully.
- Elapsed time: 00:20:56.
- Accounting: `logs/slurm/full_pipeline_20260507T233513Z/2779674_sacct.txt`.
- `seff`: unavailable on this cluster login environment (`seff: command not found`), recorded in `logs/slurm/full_pipeline_20260507T233513Z/2779674_seff.txt`.
- Final outputs produced: `outputs/final/Spikr_predictions.csv`, `notebooks/Spikr_model.ipynb`, `outputs/final/Spikr_data.zip`, `outputs/final/Spikr_submission.zip`.
- Full matrices: written under `data/model_matrix_*` and `data/eval_features_*`.
- Baseline gate: passed; selected baselines were DE-LU `B3_12w_transition_prior` and ES `B4_robust_blended_transition_prior`.
- LightGBM gate: passed; 140 quantile/feature-set models trained.
- Final model selection: DE-LU `lgbm_delta de_lu_F5_q0_48_delta`; ES `lgbm_delta es_F3_q0_42_delta`.
- Validation: final statement CEST and sample-offset CSVs validate; pytest passed (`10 passed`); notebook executed offline to `outputs/final/Spikr_model_executed.ipynb`; package unzip validation passed.
- Private data check: final data zip excludes `.env`, `data_raw/`, smoke artifacts, and Electricity Maps paths.
- Final data zip file count: 36.
