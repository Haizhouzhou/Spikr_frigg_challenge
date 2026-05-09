# Reviewer Run Instructions

This is the lightweight judge path for the final Spikr submission.

## Fast offline path

Run from the repository root:

```bash
cd ~/Electricity_Price/Spikr
python -m src.validate_submission outputs/final/Spikr_predictions.csv
jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output outputs/final/Spikr_model_executed.ipynb
```

The notebook reads local files under `data/`, validates the final predictions CSV, checks the DE-LU/ES shared feature vocabulary, loads frozen model-selection and self-evaluation reports, and plots the final forecast plus the long-term demo. It does not retrain models or rewrite final package artifacts in default mode.

## Expected final artifacts

```text
outputs/final/Spikr_predictions.csv
notebooks/Spikr_model.ipynb
outputs/final/Spikr_data.zip
outputs/final/Spikr_submission.zip
```

## Optional full research path

Only run these commands when you intentionally want to rebuild research artifacts:

```bash
python -m src.scripts.05_validate_data
python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.18_train_lgbm_qsweep
python -m src.scripts.19_select_final_model
python -m src.scripts.21_predict_eval_window
python -m src.scripts.23_build_submission_package
python -m src.validate_submission outputs/final/Spikr_predictions.csv
```

## Optional self-evaluation path

The full self-evaluation outputs are already frozen under `self_evaluation/`. The lightweight test path is:

```bash
.venv_selfeval/bin/python -m pytest -q self_evaluation/tests
```

The notebook default leaves `RUN_SELF_EVALUATION = False` so it does not launch long self-evaluation jobs.

