# Spikr — Market-Aware Day-Ahead Power Price Forecasting
The system combines latest-known market curves, weather-driven residual-load proxies, fuel signals, transition baselines, and zone-specific LightGBM quantile models.

 # [Interactive demo](https://spikr-pi.vercel.app/)

<img width="1847" height="1007" alt="image" src="https://github.com/user-attachments/assets/e621a6ad-b2fe-482c-8ba5-f696b90c2a9e" />
Webapp link: (https://spikr-pi.vercel.app/)


The core idea is simple:

```text
forecast target price = latest legally known DAA curve + learned transition delta
````

This lets the model use the most recent legal market state without leaking the unknown target auction.

![Spikr architecture](docs/figures/spikr_architecture.png)

---

## What to Review

The main judging artifacts are:

```text
outputs/final/Spikr_predictions.csv
notebooks/Spikr_model.ipynb
outputs/final/Spikr_data.zip
```

The notebook is the primary technical artifact. It runs offline, reads only from `data/`, validates the final CSV, explains the methodology, and shows the DE-LU vs ES model comparison.

If `data/` is not present after cloning the repository, recreate it from the provided data zip:

```bash
unzip outputs/final/Spikr_data.zip -d .
```

Then run:

```bash
python -m src.scripts.05_validate_data
python -m src.validate_submission outputs/final/Spikr_predictions.csv

jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output outputs/final/Spikr_model_executed.ipynb
```

---

## Forecasting Strategy

Spikr treats the evaluation as a short-term market-transition problem, not as a generic time-series extrapolation problem.

At the official forecast cutoff, the target DAA prices are unknown, but recent legal auction curves are available. We use those curves as market-state anchors and model the transition into the target day.

The short-term stack uses:

* latest legally known DAA curve features,
* legal price lags and rolling price statistics,
* calendar and local-hour structure,
* Open-Meteo weather features,
* weather-derived wind, solar, load, and residual-load proxies,
* MIBGAS gas-price proxy,
* LightGBM quantile delta models,
* robust transition-prior baselines.

The submitted central forecast is optimized for the challenge’s asymmetric `q = 0.45` pinball loss, where overprediction is penalized more than underprediction.

Final selected models:

| Zone  | Model        | Feature set | Selected central quantile |
| ----- | ------------ | ----------: | ------------------------: |
| DE-LU | `lgbm_delta` |          F5 |                      0.48 |
| ES    | `lgbm_delta` |          F3 |                      0.42 |

---

## Same Feature Vocabulary, Different Market Responses

The challenge requires both zones to use the same feature types. Spikr enforces the same feature columns and formulas for DE-LU and ES, then trains separate models so the learned market responses can differ.

| Feature family           | DE-LU interpretation                           | ES interpretation                                      |
| ------------------------ | ---------------------------------------------- | ------------------------------------------------------ |
| Previous-known DAA curve | Market-state and volatility anchor             | Market-state and curve-shape anchor                    |
| Wind / residual load     | Strong low-price and negative-price signal     | Useful, but less dominant than solar                   |
| Solar / ramp structure   | Important during high-renewable low-load hours | Central to midday compression and evening rebound      |
| Gas proxy                | Thermal marginal-cost and scarcity signal      | Important outside solar hours and during evening ramps |
| Calendar                 | Shared weekday/hourly structure                | Shared weekday/hourly structure                        |

The notebook includes a direct feature-column equality check for the two zones.

---

## Data Surface

The final model and notebook use frozen local data. APIs were used only to create reproducible snapshots before packaging.

| Layer                | Source                | Role                                  |
| -------------------- | --------------------- | ------------------------------------- |
| Day-ahead prices     | ENTSO-E               | target, lags, previous-known curves   |
| Weather              | Open-Meteo            | forecast features and weather proxies |
| Gas proxy            | MIBGAS                | fuel-price signal                     |
| ES price cross-check | OMIE                  | validation / fallback                 |
| Backup price data    | Energy-Charts         | cross-check / fallback                |
| Long-term context    | Ember, Eurostat, ERAA | structural scenario branch            |
| Private benchmark    | Electricity Maps      | excluded from final model data        |

Electricity Maps is excluded from final matrices and the data zip because of ML-training and redistribution-risk considerations.

Final offline data surface:

| File                         |   Rows |
| ---------------------------- | -----: |
| `prices.parquet`             | 41,207 |
| `weather.parquet`            | 41,328 |
| `fuel_features.parquet`      |  1,224 |
| `long_term_ember.parquet`    |  1,953 |
| `long_term_eurostat.parquet` | 17,903 |

Research matrix:

```text
843 target days
40,464 training rows
105 shared features
140 LightGBM models trained during q-sweep
```

---

## Validation

We did not rely on random splits. The final model was tested on historical challenge-like windows with causal cutoff logic.

Self-evaluation summary:

```text
228 historical windows
912 zone/weather-mode folds
0 leakage failures
```

Primary interpretation mode:

```text
strict_no_weather
```

| Zone  | Best baseline pinball | LGBM pinball | Improvement |
| ----- | --------------------: | -----------: | ----------: |
| DE-LU |               16.1410 |      14.8306 |        8.1% |
| ES    |                8.2150 |       7.0958 |       13.6% |

Additional checks:

| Metric                                |  DE-LU |    ES |
| ------------------------------------- | -----: | ----: |
| Overprediction frequency              |  0.464 | 0.433 |
| Interval coverage                     |  0.844 | 0.887 |
| Final forecast inside analog envelope | 100.0% | 95.8% |

Final self-evaluation recommendation:

```text
KEEP_FINAL_LGBM_MODELS
```

The interval coverage is below the nominal 95% target, so we treat the bands as useful uncertainty intervals rather than fully calibrated 95% coverage guarantees. The primary optimized metric is the central `q = 0.45` pinball loss.

---

## Leakage Controls

Spikr’s core timing rule is:

```text
available_at_utc <= simulated_as_of_utc
```

The pipeline prevents:

* target-day actual prices as features,
* post-cutoff data in historical folds,
* private benchmark data in final matrices,
* leakage from the official evaluation day into self-evaluation,
* different feature vocabularies across DE-LU and ES.

Weather is reported under two modes:

| Mode                         | Meaning                                                               |
| ---------------------------- | --------------------------------------------------------------------- |
| `strict_no_weather`          | most conservative causal interpretation                               |
| `weather_archive_assumption` | uses archived forecast-like weather features with explicit disclosure |

The final notebook runs offline and validates the prediction CSV directly.

---

## Horizon-Aware Design

The official 24-hour forecast uses the short-term operational branch.

The repository also includes a long-term structural branch for the “tomorrow to twenty years” requirement. It uses Ember, Eurostat, and ERAA context to build seasonal and scenario-based forecasts with uncertainty that widens over horizon.

This long-term branch is separate from the evaluated 24-hour prediction. It is included to show how the same system can degrade gracefully when granular short-term signals are unavailable.

---

## Repository Layout

```text
Spikr/
  data_cleaning/      data preparation scripts
  docs/figures/       architecture and visual assets
  experiments/        model-selection and validation outputs
  models/             trained research/final model artifacts
  notebooks/          final reproducible notebook
  outputs/            final predictions, data zip, and submission zip
  plan/               planning and methodology notes
  self_evaluation/    historical causal evaluation suite
  src/                data, feature, model, validation, and packaging code
  tests/              project tests
```

Important generated artifacts:

```text
outputs/final/Spikr_predictions.csv
notebooks/Spikr_model.ipynb
outputs/final/Spikr_data.zip
outputs/final/Spikr_submission.zip
```

---

## Reproduction Commands

### Lightweight judge path

```bash
unzip outputs/final/Spikr_data.zip -d .

python -m src.scripts.05_validate_data
python -m src.validate_submission outputs/final/Spikr_predictions.csv

jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output outputs/final/Spikr_model_executed.ipynb
```

### Full research pipeline

```bash
python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.18_train_lgbm_qsweep
python -m src.scripts.19_select_final_model
python -m src.scripts.21_predict_eval_window
python -m src.scripts.23_build_submission_package
```

The lightweight path is intended for judging. The full pipeline rebuilds the research artifacts.

---

## Self-Evaluation

The self-evaluation suite is separate from the final submission package. It reads existing `data/` matrices, does not call APIs, and writes only under `self_evaluation/`.

```bash
.venv_selfeval/bin/python -m pytest -q self_evaluation/tests
```

Reports are available under:

```text
self_evaluation/outputs/reports/
self_evaluation/outputs/tables/
self_evaluation/model_sheet/
```

Status:

```text
Main project tests: 10 passed
Self-evaluation tests: 9 passed
Final CSV validation: passed
Offline notebook execution: passed
Package unzip validation: passed
SHA256 final-artifact integrity after self-evaluation: passed
```

---

## Limitations

* Prediction intervals undercovered relative to a nominal 95% target.
* DE-LU solar-noon and high-volatility regimes remain the hardest slices.
* The short-term MVP does not include a direct Spanish hydro-reservoir feature.
* The long-term branch is structural and scenario-oriented; it is not a precise twenty-year hourly oracle.
* A final legal data refresh close to the deadline can improve latest-known-curve features if the competition process allows it.

---

## The work

Spikr is designed as a handover-ready forecasting workflow, not just a fitted model. It combines market timing, causal validation, robust baselines, zone-specific learned responses, probabilistic forecasts, and offline reproducibility.

The result is a system that can produce the required 24-hour forecast, explain why DE-LU and ES behave differently, and extend the same architecture toward longer-horizon structural scenari
```
