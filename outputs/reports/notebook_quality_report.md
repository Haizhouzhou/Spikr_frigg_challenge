# Notebook Quality Report

Generated: 2026-05-10T01:50:40+02:00

## Final notebook

- Notebook: `notebooks/Spikr_model.ipynb`
- Cell count: 36
- Markdown cells: 18
- Code cells: 18
- Top dependency cell: present (`%pip install -q pandas numpy pyarrow matplotlib lightgbm`)
- Default modes: `RUN_FULL_TRAINING = False`, `RUN_SELF_EVALUATION = False`, `RUN_LONG_TERM_DEMO = True`, `FAST_MODE = True`
- Stable notebook cell IDs: present
- Repository import path setup: present (`ROOT` is inserted into `sys.path`)
- Rendered notebook outputs: present in the main notebook (`18` output-bearing code cells)
- Model retraining in notebook: disabled by default and not executed

## Naming audit

The existing final artifacts use `Spikr`, so the notebook and README were kept on `Spikr` instead of renaming artifacts:

- `outputs/final/Spikr_predictions.csv`
- `notebooks/Spikr_model.ipynb`
- `outputs/final/Spikr_data.zip`
- `outputs/final/Spikr_submission.zip`

No alternate project-name spelling remains in `README.md`, `notebooks/Spikr_model.ipynb`, `data/metadata/`, `models/final/`, `outputs/final/package_validation_report.json`, or the judge-facing self-evaluation model-sheet/report text checked during this pass.

## Required sections

All requested notebook sections are present:

1. Title And Executive Summary
2. How To Run This Notebook
3. Challenge Interpretation
4. Data Stack And Offline Reproducibility
5. Leakage-Control Policy
6. Data Loading
7. Feature Vocabulary
8. EDA And Cross-Zone Comparison
9. Modeling Methodology
10. Baselines And Validation
11. Self-Evaluation And Risk Controls
12. Prediction Intervals
13. Final Evaluation-Window Predictions
14. Long-Term Forecasting Demo
15. How To Reproduce The Full Research Pipeline
16. Final Deliverables And Package Validation
17. Limitations And Next Steps
18. Conclusion

## Static checks

- No alternate project-name spelling occurrences in the notebook.
- No `data_raw` occurrences in the notebook source.
- No live-call markers in notebook code: `requests`, `urllib`, `http://`, `https://`, `openmeteo`, `open_meteo`.
- `Electricity Maps` appears only in markdown exclusion/decision text, not in code.
- Final validator cell is present and calls `src.validation.submission.validate_submission`.
- Same-feature-vocabulary assertion is present for DE-LU and ES historical/eval feature matrices.
- In-memory prediction reproduction is present and mirrors the final prediction script from frozen `experiments/results/lgbm_eval_predictions.csv` plus the selected-model report without writing `outputs/final/`.
- Final CSV snapshot equality check is present against `data/final_prediction_snapshot.csv` when available.
- Nbconvert execution passed in conda `elec`; executed notebook has no error outputs.
- Main notebook is executed in place, and `outputs/final/Spikr_model_executed.ipynb` is an identical executed copy.

## Final package artifact hashes

These final package artifacts were not modified by this notebook polishing pass:

```text
895fd1ae1257c73da51d2bbb048171f0242fb7e4bc27910b8eb63650799ce4e4  outputs/final/Spikr_predictions.csv
9a962b1ca0c8a317f2c3c9ca2541a792250654867e75bd8e9b286fe4212aa740  outputs/final/Spikr_data.zip
4314259579c01e82de2b15291bedb9c184318b41f415ffe2819b2f3b4945cbbf  outputs/final/Spikr_submission.zip
```
