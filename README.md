# Spikr — Leakage-Safe Day-Ahead Electricity Price Forecasting for DE-LU and ES

A market-aware, offline-reproducible probabilistic forecasting system for the Frigg Challenge, optimized for asymmetric q=0.45 pinball loss and designed to scale from D+2 operational forecasts to long-term structural scenarios.

## At A Glance

- Forecast target: DE-LU and ES Day-Ahead Auction electricity prices.
- Final window: 24 hourly slots, 2026-05-11T00:00:00Z through 2026-05-11T23:00:00Z.
- Local export window: 2026-05-11T02:00:00+02:00 through 2026-05-12T01:00:00+02:00.
- Core idea: predict the transition from the latest legally known DAA curve instead of forecasting absolute prices from scratch.
- Model: LightGBM quantile delta models, selected against robust transition-prior baselines B0-B5.
- Validation: 228 historical windows, 912 zone/weather-mode folds, 0 leakage failures.
- Result: selected LightGBM models beat the strongest transition baseline in both zones under the primary strict-no-weather interpretation.
- Reproducibility: final notebook runs offline from `data/` only; no API calls are needed for judging.
- Final deliverables: predictions CSV, notebook, data zip, and submission zip under `outputs/final/`.

## Reviewer Run Path

For judging, use the lightweight offline path: run `notebooks/Spikr_model.ipynb` from the repository root and validate `outputs/final/Spikr_predictions.csv`. The notebook reads local files under `data/`, validates the final CSV, and explains the optional full research and self-evaluation paths without rerunning the 140-model q-sweep by default.

## Architecture

![Spikr architecture](docs/figures/spikr_architecture.png)

## Why This Approach

Day-ahead electricity prices are not smooth time series. They are regime-dependent market clearing outcomes driven by load, renewable availability, fuel costs, imports, outages, calendar effects, and strategic bidding. DE-LU and ES also respond differently: DE-LU is more exposed to wind and residual-load regimes, while ES has stronger solar-midday and evening-ramp structure.

The official task is a D+2-style Monday forecast. At that horizon, the latest legally available DAA curve is a highly informative market-state anchor: it already encodes recent scarcity, bidding behavior, renewable surprises, and marginal technology expectations. Spikr therefore models the hour-by-hour transition from that known curve to the target day, rather than asking a model to relearn the absolute price level from raw covariates alone.

The challenge score uses asymmetric q=0.45 pinball loss, which makes overprediction slightly more expensive than underprediction. The submitted central forecast is therefore not a generic median; it is selected as a conservative central forecast with zone-specific q-star tuning:

| Zone | Selected model | Feature set | q-star |
|---|---|---:|---:|
| DE-LU | `lgbm_delta` | F5 | 0.48 |
| ES | `lgbm_delta` | F3 | 0.42 |

## Forecasting System

Spikr is built as a horizon-aware forecasting stack.

**Short-term operational expert**

- Previous-known-curve transition features from legal historical DAA prices.
- Calendar structure: hour, weekday, month, holiday-like timing, and target-window geometry.
- Legal price lags and rolling transition summaries.
- Open-Meteo forecast/weather features.
- Weather-derived renewable and residual-load proxies.
- MIBGAS gas proxy for thermal marginal-price pressure.
- LightGBM quantile delta model trained separately for DE-LU and ES.

**Baseline safety layer**

Spikr carries strong transition-prior baselines B0-B5, including latest-known-curve, 4-week and 12-week transition priors, robust blended priors, and same-weekday rolling profiles. These baselines are not cosmetic: the selected LightGBM model is accepted only when it beats the strongest baseline on causal historical folds.

**Model selector**

The short-term selector compares the learned delta model against transition baselines under q=0.45-oriented validation. Final selected models were:

- DE-LU: `lgbm_delta / F5 / q0.48`.
- ES: `lgbm_delta / F3 / q0.42`.

**Long-term branch**

The repository also contains a structural/seasonal branch using Ember, Eurostat, and ERAA scenario context. This branch supports qualitative and arbitrary-horizon reasoning, but it does not affect the official 24-hour forecast.

**Timestamp export**

The modeling surface is UTC internally. The final CSV is exported in local Europe/Berlin CEST strings for the competition contract.

## Same-Feature-Vocabulary Rule

DE-LU and ES use identical feature columns and formulas. The project deliberately avoids giving one zone an easier feature surface than the other. Instead, separate learned models estimate different market responses to the same information set.

| Feature family | Expected DE-LU role | Expected ES role |
|---|---|---|
| Wind and residual load | Strong scarcity and negative-price regime signal | Useful, but usually secondary to solar/ramp effects |
| Solar and ramp structure | Important around low-load/high-renewable hours | Strong midday price compression and evening ramp signal |
| Gas proxy | Thermal marginal level and evening scarcity anchor | Thermal marginal level, especially outside solar hours |
| Previous-known DAA curve | Market-state anchor and volatility reference | Market-state anchor and curve-shape reference |
| Calendar | Shared hourly, weekday, spring, and Monday structure | Shared hourly, weekday, spring, and Monday structure |

## Data Stack

| Data layer | Source | Role | Final model use |
|---|---|---|---|
| DAA prices | ENTSO-E | Target, lags, known curves | yes |
| Weather | Open-Meteo | Forecast features | yes |
| Gas | MIBGAS | Fuel proxy | yes |
| ES cross-check | OMIE | Price validation/fallback | cross-check |
| Backup price data | Energy-Charts | Fallback | backup |
| Long-term context | Ember, Eurostat, ERAA | Structural scenarios | long-term only |
| Private benchmark | Electricity Maps | Excluded | no |

The final notebook reads from `data/` only. API calls were used only to create frozen local snapshots during acquisition and are not required for reproduction. Electricity Maps is excluded from final model data because of ML-training and redistribution risk.

Data volume in the final offline surface:

- `prices.parquet`: 41,207 rows.
- `weather.parquet`: 41,328 rows.
- `fuel_features.parquet`: 1,224 rows.
- `long_term_ember.parquet`: 1,953 rows.
- `long_term_eurostat.parquet`: 17,903 rows.
- Full model matrix build: 843 target days, 40,464 training rows, 105 shared features.
- LightGBM q-sweep: 140 models trained in the research pipeline.

## Leakage Control And Reproducibility

Spikr treats timing as a first-class modeling constraint.

- Legal rows satisfy `available_at_utc <= simulated_as_of_utc`.
- Historical self-evaluation excludes the official 2026-05-11 target date.
- Target-day actual prices are never used as features.
- Final notebook execution is offline from `data/` only.
- Weather availability is reported in two modes:
  - `strict_no_weather`: removes weather and weather-derived columns for the most conservative causal interpretation.
  - `weather_archive_assumption`: retains forecast-like weather features and discloses the archive availability assumption.
- Final artifacts passed validation, package unzip checks, and SHA256 integrity comparison after self-evaluation.

This means the validation story is not just a leaderboard estimate; it is an audit trail for what was knowable at forecast time.

## Validation And Self-Evaluation

Primary interpretation mode: `strict_no_weather`.

| Zone | Best baseline pinball | LGBM pinball | Improvement |
|---|---:|---:|---:|
| DE-LU | 16.1410 | 14.8306 | 8.1% |
| ES | 8.2150 | 7.0958 | 13.6% |

Self-evaluation summary:

- 228 unique historical windows.
- 912 zone/weather-mode folds.
- 0 leakage failures.
- Overprediction frequency: DE-LU 0.464, ES 0.433.
- Interval coverage: DE-LU 0.844, ES 0.887.
- Analog envelope: DE-LU 100.0% inside, ES 95.8% inside using 39 analog days.
- Final self-evaluation recommendation: `KEEP_FINAL_LGBM_MODELS`.

The intervals are below a nominal 95% target and should be interpreted as useful uncertainty bands rather than fully calibrated 95% prediction intervals. The primary competition objective is central-forecast pinball loss, where the selected LightGBM models beat the best transition baseline in both zones.

## Repository Layout

```text
Spikr/
  data/              offline inputs used by the final notebook
  data_raw/          frozen acquisition snapshots, not notebook inputs
  data_raw_audit/    source audits, manifests, and coverage reports
  notebooks/         final notebook and notebook execution artifacts
  outputs/           fallback, reports, and final submission artifacts
  self_evaluation/   causal historical fold evaluation suite
  src/               data, feature, model, validation, and packaging code
  models/            trained research/final model artifacts
  experiments/       model selection and experimental outputs
  plan/              planning and project notes
```

The final submission zip contains `Spikr_predictions.csv`, `Spikr_model.ipynb`, and `Spikr_data.zip`. The data zip contains the offline `data/` surface and metadata needed by the notebook. Raw acquisition folders, self-evaluation outputs, model artifacts, experiments, and development logs are repository evidence, but they are not required inside the final submission package.

## How To Reproduce

Reproduce and validate the final notebook/package from frozen local data:

```bash
cd ~/Electricity_Price/Spikr

python -m src.scripts.05_validate_data
python -m src.validate_submission outputs/final/Spikr_predictions.csv
jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output outputs/final/Spikr_model_executed.ipynb
```

Rerun the full research pipeline, including model-matrix construction, baselines, q-sweep, model selection, prediction, and package build:

```bash
python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.18_train_lgbm_qsweep
python -m src.scripts.19_select_final_model
python -m src.scripts.21_predict_eval_window
python -m src.scripts.23_build_submission_package
```

The first block is the judging-oriented offline reproduction path. The second block is the full research pipeline and will retrain or regenerate artifacts.

## Self-Evaluation

The self-evaluation suite is separate from the final submission package. It reads existing `data/` matrices, never calls live APIs, and writes only under `self_evaluation/`.

```bash
.venv_selfeval/bin/python -m pytest -q self_evaluation/tests
```

The full LightGBM self-evaluation was run on Slurm CPU resources and produced reports under:

```text
self_evaluation/outputs/reports/
self_evaluation/outputs/tables/
self_evaluation/model_sheet/
```

Current validation status:

- Main project tests: 10 passed.
- Self-evaluation tests: 9 passed.
- Final CSV validates.
- Final notebook executed offline successfully.
- Package unzip validation passed.
- Final artifacts were unchanged after self-evaluation by SHA256 comparison.

## Final Deliverables

```text
outputs/final/Spikr_predictions.csv
notebooks/Spikr_model.ipynb
outputs/final/Spikr_data.zip
outputs/final/Spikr_submission.zip
```

## Limitations

- Prediction intervals undercovered relative to a nominal 95% target; central q=0.45 pinball performance is the primary optimized objective.
- DE-LU solar-noon and high-volatility regimes remain the hardest slices.
- The MVP short-term model does not include a direct ES hydro-reservoir feature.
- The long-term branch is structural and scenario-oriented; it is not a precise 20-year hourly oracle.
- A final refresh close to deadline can improve latest-curve features if the competition process allows rerunning the acquisition and packaging pipeline.

## Why Judges Should Care

Spikr is not just a fitted model. It is an operational electricity-market forecasting system that respects market timing, audits leakage, explains zone differences, compares against serious transition baselines, produces probabilistic forecasts, and can be handed over and rerun offline. The design is deliberately practical: use the latest legal market curve as the live-score anchor, let zone-specific LightGBM models learn the transition, and keep enough baselines and audits around the model to know when it should be trusted.
