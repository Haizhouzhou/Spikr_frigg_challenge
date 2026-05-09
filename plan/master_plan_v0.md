# Spikr Master Plan v0 — Autonomous Research, Modeling, Validation, and Submission Plan

**Project:** Frigg / Spikr Electricity Price Forecasting Challenge  
**Team:** Spikr  
**Repository target:** `~/Electricity_Price/Spikr`  
**Plan file:** `master_plan_v0.md`  
**Plan status:** repo-ready autonomous execution plan for Codex / agentic development  
**Primary objective:** produce the strongest valid 24-hour DE-LU and ES Day-Ahead Auction forecast while preserving a professional, leakage-safe, offline-reproducible, horizon-aware forecasting system.

---

## 0. Executive Decision

Yes: this project should be developed as an **automated data-driven research pipeline**.

The right operating model is:

```text
auto-develop → auto-test → auto-train → auto-select → auto-analyze → auto-improve → auto-package
```

However, automation must be constrained by hard research and submission gates. The agent must never “improve” the model by using leaked target information, changing the official row grid, using non-final data sources, breaking the same-feature-vocabulary rule, or overfitting a validation split that does not resemble the official target.

The winning plan is not to build the most exotic architecture. It is to build a **leakage-safe, market-aware, Monday-transition forecasting system** that uses the latest legal known price curve, weather forecasts, fuel proxies, and robust validation to select the best model or baseline for each zone.

---

## 1. Non-Negotiable Success Criteria

A run is successful only if all criteria below pass.

### 1.1 Official deliverables

The final archive must contain exactly:

```text
Spikr_predictions.csv
Spikr_model.ipynb
Spikr_data.zip
```

The predictions file must contain exactly 24 data rows and exactly these columns, in this order:

```text
timestamp
DE-LU p025
DE-LU p50
DE-LU p975
ES p025
ES p50
ES p975
```

No missing values are allowed. Intervals must satisfy:

```text
p025 <= p50 <= p975
```

for every row and zone.

### 1.2 Offline reproducibility

The final notebook must run offline using only files under:

```text
data/
```

No final notebook cell may call live APIs, scrape websites, or read from `data_raw/` directly.

### 1.3 Leakage safety

Every feature used for a historical or evaluation prediction must be legal at its corresponding simulated or real cutoff:

```python
feature_available_at_utc <= simulated_as_of_utc
```

For the official evaluation window:

```python
AS_OF_UTC = pd.Timestamp("2026-05-09T21:59:00Z")
```

Rows with future-valid forecasts are legal only if their issue or fetch time is before the cutoff. Target-day actual prices, actual generation, actual load, and any post-cutoff publication are illegal.

### 1.4 Same-feature-vocabulary rule

DE-LU and ES may use separate models, different hyperparameters, and different learned weights, but they must use identical feature columns and identical feature formulas.

Required assertion:

```python
assert list(X_de_lu.columns) == list(X_es.columns)
```

### 1.5 Always keep a valid fallback

At every stage, the pipeline must preserve a valid fallback file:

```text
outputs/fallback/Spikr_predictions_valid_fallback.csv
```

No experiment may overwrite the fallback unless the replacement has passed every submission validator.

---

## 2. Competition Interpretation

### 2.1 Scored task

The scored task is a 24-hour forecast for both zones:

```text
DE-LU
ES
```

Internal target grid:

```text
2026-05-11T00:00:00Z
...
2026-05-11T23:00:00Z
```

This is a short-term D+2-style forecast from the perspective of:

```text
2026-05-09T21:59:00Z
```

The official score is applied to the submitted central forecast column named `p50`, using asymmetric pinball loss with:

```python
q = 0.45
```

Therefore, `p50` should be optimized as the **loss-optimal central forecast**, not blindly as a statistical median.

### 2.2 Timestamp ambiguity and required handling

The challenge text says the evaluation window starts at:

```text
Monday 11 May 2026 at 02:00 CEST (= 00:00 GMT)
```

CEST is UTC+02, so the timestamp that corresponds to `2026-05-11T00:00:00Z` is:

```text
2026-05-11T02:00:00+02:00
```

However, the supplied sample predictions use `+01:00`, for example:

```text
2026-05-11T02:00:00+01:00
```

That sample offset is inconsistent with CEST and with the stated UTC equivalence. This is a high-risk formatting ambiguity.

The repository must implement both export modes:

```text
statement_cest          -> 2026-05-11T02:00:00+02:00 ... 2026-05-12T01:00:00+02:00
sample_offset_compat   -> 2026-05-11T02:00:00+01:00 ... 2026-05-12T01:00:00+01:00
```

The canonical internal forecast always uses the UTC grid:

```text
2026-05-11 00:00Z through 2026-05-11 23:00Z
```

The timestamp string is an export-layer decision only. Forecast values must not be shifted when changing export mode.

Final selection rule:

1. If an official validator or organizer clarification exists, use the mode it accepts.
2. If the evaluator parses timestamps to UTC, use `statement_cest`.
3. If the evaluator requires exact sample-style strings, use `sample_offset_compat`.
4. If no clarification exists, default to `statement_cest`, and also package a clearly named fallback copy using sample-compatible timestamps.

Generated files:

```text
outputs/final/Spikr_predictions.csv
outputs/final/Spikr_predictions_statement_cest.csv
outputs/final/Spikr_predictions_sample_offset_compat.csv
outputs/final/timestamp_mode_report.json
```

### 2.3 Local delivery-day tail

The internal UTC target day maps to two local calendar dates:

```text
2026-05-11 00:00–21:00 UTC -> Monday 02:00–23:00 CEST
2026-05-11 22:00–23:00 UTC -> Tuesday 00:00–01:00 CEST
```

The last two rows are local Tuesday tail hours. Feature engineering must avoid accidental use of Monday delivery auction prices or Tuesday delivery prices that would not be known before cutoff.

Add feature:

```text
is_local_delivery_day_tail
```

and validate lag selection explicitly for the final two rows.

---

## 3. Current Data Surface

The project already has an offline data surface. Final notebooks should read from `data/` only.

### 3.1 Clean files

| File | Source | Layer | Rows | Date range | Use decision |
|---|---:|---|---:|---|---|
| `data/prices.parquet` | ENTSO-E / cross-checks | clean | 41,207 | 2023-12-31 23:00 UTC to 2026-05-08 21:00 UTC | use now |
| `data/weather.parquet` | Open-Meteo | clean | 41,328 | 2024-01-01 00:00 UTC to 2026-05-11 23:00 UTC | use now |
| `data/fuel_features.parquet` | MIBGAS | clean | 1,224 | 2023-01-01 to 2026-05-08 | use now |
| `data/feature_store_de_lu.parquet` | feature builder | clean | 24 | 2026-05-11 00:00–23:00 UTC | evaluation features |
| `data/feature_store_es.parquet` | feature builder | clean | 24 | 2026-05-11 00:00–23:00 UTC | evaluation features |
| `data/long_term_ember.parquet` | Ember | long term | 1,953 | mixed | long-term only |
| `data/long_term_eurostat.parquet` | Eurostat | long term | 17,903 | 2015-01-01 to 2026-03-01 | long-term only |
| `data/long_term_scenario_inputs.parquet` | Spikr | long term | 210 | mixed | long-term only |

### 3.2 Source policy

Use for official short-term model:

```text
ENTSO-E price data
Open-Meteo weather forecast features
MIBGAS daily gas/fuel proxy
calendar features
legal historical price features
legal previous-known-curve features
```

Use for cross-check or fallback only:

```text
OMIE
Energy-Charts
```

Use for long-term narrative only:

```text
Ember
Eurostat
ERAA inventory / scenario metadata
long_term_scenario_inputs.parquet
```

Never use in final model matrices:

```text
Electricity Maps
private benchmark rows
non-redistributable data
post-cutoff target data
```

### 3.3 Metadata artifacts

The following files should exist and be used for documentation and validation:

```text
data/README_DATA.md
data/metadata/dataset_catalog.csv
data/metadata/column_dictionary.csv
data/metadata/dataset_usability_matrix.csv
data/metadata/feature_opportunities.csv
data/metadata/source_manifest.csv
```

Known catalog facts:

```text
Column-dictionary entries: 34,099
Target columns detected: price_eur_mwh, MIBGAS Daily Price [EUR/MWh]
Weather columns detected: temperature_2m, wind_speed_100m, shortwave_radiation, cloud_cover, precipitation
Fuel columns detected: regional_gas_proxy, gas_proxy_7d_mean, gas_proxy_30d_mean, gas_proxy_change_1d, gas_proxy_change_7d
Feature opportunities: 40 total, 30 MVP candidates
No blocking catalog issues
```

---

## 4. Research Thesis

### 4.1 Core thesis

The official target is not a generic hourly forecast. It is a **Monday-after-weekend transition forecast**.

The most important model spine should be:

```text
latest legal known DAA curve
        + learned transition delta
        + weather/residual-load adjustment
        + fuel/level adjustment
        + zone-specific market response
```

Preferred target transformation:

```python
y_delta = price_eur_mwh - previous_known_curve_same_local_hour_price
```

Final reconstruction:

```python
prediction_price = previous_known_curve_same_local_hour_price + predicted_delta
```

This is more robust than direct absolute price prediction because the latest known curve embeds the current market level, recent volatility, fuel regime, renewable expectations, and auction sentiment.

### 4.2 DE-LU market hypothesis

DE-LU is expected to be:

```text
wind-sensitive
solar-cannibalization-sensitive
highly interconnected
negative-price-prone
volatile during low residual-load regimes
sensitive to scarcity in morning and evening ramps
```

Expected feature behavior:

| Feature family | Expected DE-LU role |
|---|---|
| `wind_speed_100m`, `wind_proxy` | strong price suppression, especially at night and low load |
| `shortwave_radiation`, `solar_proxy` | midday price suppression, negative-price risk |
| `residual_load_proxy` | strong nonlinear price driver |
| `residual_load_ramp` | morning/evening ramp risk |
| `previous_known_curve_*` | captures connected European price regime |
| `regional_gas_proxy` | thermal marginal-cost level, especially scarcity hours |
| recent volatility | interval width and tail risk |

Important DE-LU validation slices:

```text
negative price hours
solar-noon hours
high-wind hours
low-residual-load hours
evening-ramp hours
recent high-volatility hours
```

### 4.3 ES market hypothesis

Spain is expected to be:

```text
solar-dominant
more isolated than DE-LU
sensitive to post-solar evening ramps
cooling-load-sensitive in warm periods
gas-sensitive during low-renewable or high-residual-load hours
hydro-state-sensitive, though direct reservoir data is not currently in the MVP data surface
```

Expected feature behavior:

| Feature family | Expected ES role |
|---|---|
| `shortwave_radiation`, `solar_proxy` | dominant midday price compression |
| `temperature_2m`, `load_proxy` | cooling-load signal in warm season |
| `residual_load_ramp` | post-solar evening scarcity signal |
| `regional_gas_proxy` | CCGT marginal-cost level, especially evening |
| `cloud_cover`, `precipitation` | weak indirect hydro/solar uncertainty signals |
| `previous_known_curve_*` | captures Iberian market regime |

Important ES validation slices:

```text
solar-midday hours
post-solar evening ramp
warm-temperature workday hours
low-solar high-demand hours
gas-sensitive high-residual-load hours
```

### 4.4 Same features, different economics

The models should use identical features, but their learned response functions should differ.

Example:

```text
wind_proxy may dominate DE-LU residual price movements;
solar_proxy and evening residual-load ramp may dominate ES shape movements.
```

The notebook must explain these differences with validation metrics, feature importance, partial dependence, SHAP if available, and side-by-side plots.

---

## 5. Horizon-Aware Architecture

The submitted 24-hour forecast uses the short-term model. The notebook must still demonstrate a system that can handle arbitrary horizons.

### 5.1 Regime split

| Horizon | Method | Purpose |
|---|---|---|
| 0–7 days | leakage-safe short-term feature model | official evaluation and operational forecast |
| 8–90 days | seasonal profile + recent level adjustment + weather unavailable fallback | medium-term continuity |
| 3 months–3 years | structural seasonal model + fuel/demand/renewables scenario adjustment | planning horizon |
| 3–20 years | scenario-based structural forecast with wide intervals | investment narrative |

### 5.2 Short-term model

For the official evaluation window:

```text
primary = latest-known-curve transition model
secondary = LightGBM quantile delta model
fallback = robust transition baseline
```

### 5.3 Long-term model

The long-term module is for compliance and qualitative score only. It must not change the official 24-hour forecast.

Long-term formula:

```text
long_term_p50(zone, timestamp)
    = seasonal_hour_month_profile(zone, hour, month)
    + recent_level_anchor(zone)
    + fuel_or_inflation_scenario_adjustment(zone, year)
    + demand_trend_adjustment(zone, season, year)
    + renewable_penetration_adjustment(zone, hour, year)
    + adequacy_scarcity_adjustment(zone, year)
```

Intervals widen with horizon:

```text
interval_width = historical_residual_volatility
               × horizon_multiplier
               × regime_multiplier
```

---

## 6. Feature Vocabulary

The following feature vocabulary is the MVP. It must be implemented identically for both zones.

### 6.1 Calendar features

```text
hour_utc
hour_local
hour_sin
hour_cos
day_of_week_local
is_monday
is_weekend
is_workday
is_workday_after_weekend
month
month_sin
month_cos
is_morning_ramp
is_solar_noon
is_evening_ramp
is_local_delivery_day_tail
is_holiday_proxy_optional
```

Holiday features are allowed only if the same public holiday methodology is implemented for Germany/Luxembourg and Spain or as a neutral Europe-wide calendar proxy. If holiday data is incomplete, skip it.

### 6.2 Price lag features

```text
price_lag_24h
price_lag_48h
price_lag_72h
price_lag_96h
price_lag_120h
price_lag_144h
price_lag_168h
price_lag_336h
```

Each lag must be legal under simulated as-of logic. If a lagged value is not available at a simulated cutoff, set an availability flag and impute only through documented fallback logic.

### 6.3 Rolling price features

```text
rolling_24h_mean
rolling_24h_std
rolling_7d_mean
rolling_7d_std
rolling_14d_mean
rolling_14d_std
rolling_28d_mean
rolling_28d_std
rolling_last_4_same_weekday_mean
rolling_last_4_same_weekday_std
rolling_last_8_same_weekday_mean
rolling_last_8_same_weekday_std
recent_negative_price_frequency_28d
recent_spike_frequency_28d
```

Rolling windows must include only prices known before `simulated_as_of_utc`.

### 6.4 Previous-known-curve features

This is a Tier-1 feature block.

```text
previous_known_curve_same_local_hour_price
previous_known_curve_lag_hours
previous_known_curve_available
previous_known_curve_mean
previous_known_curve_min
previous_known_curve_max
previous_known_curve_std
previous_known_curve_midday_min
previous_known_curve_evening_peak
previous_known_curve_morning_peak
previous_known_curve_cannibalization_depth
previous_known_curve_peak_to_trough
previous_known_curve_ramp_evening
previous_known_curve_ramp_morning
```

Definition:

```text
previous_known_curve = latest complete legal DAA delivery curve available before simulated_as_of_utc
```

For the evaluation target, the pipeline must report which previous known delivery curve was used for each zone.

Required report fields:

```text
zone
as_of_utc
latest_known_price_timestamp_utc
latest_known_delivery_date_local
previous_known_curve_available_at_utc
previous_known_curve_row_count
```

### 6.5 Transition-prior features

The live target is a weekend-to-Monday transition. Add hour-specific transition priors:

```text
prevcurve_to_target_delta_prior_h_4w_mean
prevcurve_to_target_delta_prior_h_4w_median
prevcurve_to_target_delta_prior_h_12w_mean
prevcurve_to_target_delta_prior_h_12w_median
prevcurve_to_target_delta_prior_h_52w_mean
prevcurve_to_target_delta_prior_h_52w_median
prevcurve_to_target_delta_prior_h_12w_trimmed
```

Definition:

```text
delta = target_day_price_at_hour_h - previous_known_curve_price_at_same_local_hour_h
```

Compute only from historical situations that mimic the target forecast setup.

### 6.6 Weather features

Use Open-Meteo weighted zone features:

```text
temperature_2m
wind_speed_100m
shortwave_radiation
cloud_cover
precipitation
```

Derived weather features:

```text
wind_speed_100m_cubed_capped
solar_proxy
wind_proxy
load_proxy
cooling_degree_proxy
heating_degree_proxy
renewable_share_proxy
residual_load_proxy
solar_ramp_proxy
wind_ramp_proxy
residual_load_ramp
```

Suggested formulas:

```python
wind_speed_100m_cubed_capped = np.minimum(wind_speed_100m, wind_cap) ** 3
solar_proxy = shortwave_radiation.clip(lower=0)
load_proxy = base + heating_degree_proxy + cooling_degree_proxy
residual_load_proxy = load_proxy - solar_proxy_scaled - wind_proxy_scaled
```

Scaling can be learned from training data or set with robust percentile normalization per zone, but the feature names and formulas must remain equivalent across zones.

### 6.7 Fuel features

Use daily MIBGAS features as slow-moving level proxies:

```text
regional_gas_proxy
gas_proxy_7d_mean
gas_proxy_30d_mean
gas_proxy_change_1d
gas_proxy_change_7d
```

Fuel features are expected to influence price level more than intraday shape.

### 6.8 Regime flags

```text
is_low_residual_load_regime
is_high_residual_load_regime
is_high_wind_regime
is_high_solar_regime
is_solar_cannibalization_hour
is_evening_scarcity_hour
is_recent_high_volatility
is_negative_price_risk_regime
```

Regime thresholds must be learned from historical percentiles per zone, using identical percentile rules.

### 6.9 Interaction features

Explicit interaction features improve interpretability:

```text
solar_noon_x_shortwave
evening_ramp_x_residual_load
morning_ramp_x_residual_load
wind_x_low_residual_load
solar_x_workday
gas_x_residual_load
temperature_x_workday
recent_volatility_x_residual_load
```

---

## 7. Historical Model Matrix Plan

### 7.1 Required outputs

Implement script:

```text
src/scripts/16_build_historical_model_matrices.py
```

Outputs:

```text
data/model_matrix_all_days_de_lu.parquet
data/model_matrix_all_days_es.parquet
data/model_matrix_mondays_de_lu.parquet
data/model_matrix_mondays_es.parquet
data/eval_features_de_lu.parquet
data/eval_features_es.parquet
data/metadata/model_matrix_report.json
```

### 7.2 All-days matrix

For each target UTC day `D` from the earliest feasible date through the latest complete historical day:

```text
target window: D 00:00–23:00 UTC
simulated_as_of_utc: D - 2 days at 21:59 UTC
rows: 24 per target day per zone
```

The D+2 setup is designed to match the official evaluation cutoff.

### 7.3 Mondays matrix

Subset where target day is Monday in the relevant local calendar.

The target-like validation subset must include:

```text
recent Mondays
spring Mondays
working-day-after-weekend Mondays
```

### 7.4 Evaluation features

Evaluation target:

```text
2026-05-11T00:00:00Z through 2026-05-11T23:00:00Z
```

Evaluation as-of:

```text
2026-05-09T21:59:00Z
```

Rows:

```text
24 rows per zone
label column omitted or set to NaN
all feature columns identical to training matrices
```

### 7.5 Matrix quality gates

The builder must fail loudly if any gate fails:

```python
assert len(eval_de_lu) == 24
assert len(eval_es) == 24
assert list(feature_cols_de_lu) == list(feature_cols_es)
assert train_de_lu["price_eur_mwh"].notna().all()
assert train_es["price_eur_mwh"].notna().all()
assert not mandatory_features_have_nan
assert no_duplicate_zone_timestamp
assert no_feature_available_after_simulated_as_of
assert no_electricity_maps_columns_or_paths
```

Report:

```text
row_count by zone and matrix
min/max target timestamp
min/max simulated_as_of_utc
missing values by feature
feature availability coverage
latest legal known curve by validation/eval run
number of Monday folds
number of spring Monday folds
```

---

## 8. Baseline Modeling Plan

Baselines must be implemented before LightGBM. They are both fallback models and sanity tests.

Implement:

```text
src/models/baselines.py
src/scripts/17_train_baselines.py
```

### 8.1 Baselines

#### B0 — 168-hour seasonal naive

```python
p50 = price_lag_168h
```

#### B1 — latest known curve

```python
p50 = previous_known_curve_same_local_hour_price
```

#### B2 — 4-week transition prior

```python
p50 = previous_known_curve_same_local_hour_price + prevcurve_to_target_delta_prior_h_4w_median
```

#### B3 — 12-week transition prior

```python
p50 = previous_known_curve_same_local_hour_price + prevcurve_to_target_delta_prior_h_12w_median
```

#### B4 — robust blended transition prior

```python
p50 = previous_known_curve_same_local_hour_price \
    + 0.5 * prevcurve_to_target_delta_prior_h_4w_median \
    + 0.5 * prevcurve_to_target_delta_prior_h_12w_median
```

#### B5 — same-weekday rolling profile

```python
p50 = rolling_last_4_same_weekday_mean
```

### 8.2 Baseline outputs

```text
experiments/results/baseline_leaderboard.csv
experiments/results/baseline_by_zone.csv
experiments/results/baseline_by_hour.csv
experiments/results/baseline_by_regime.csv
data/metadata/baseline_report.json
outputs/fallback/Spikr_predictions_valid_fallback.csv
```

### 8.3 Baseline selection rule

Select best baseline by validation score using official asymmetric loss:

```python
scoring_loss(y_true, y_pred, q=0.45)
```

Validation priority:

```text
50% recent spring Mondays
30% recent Mondays
20% all-days rolling validation
```

---

## 9. Primary Model Plan

### 9.1 Model family

Use LightGBM quantile regression as the primary tabular model.

Reasons:

```text
works well on small-to-medium tabular data
handles nonlinear interactions
supports separate quantile heads
is fast enough for automated q-sweep and ablation
is interpretable through feature importance and SHAP/fallback plots
```

Implement:

```text
src/models/lgbm_quantile.py
src/scripts/18_train_lgbm_qsweep.py
```

### 9.2 Separate models by zone

Train separate models:

```text
DE-LU model
ES model
```

with identical feature columns.

### 9.3 Preferred target

Primary target:

```python
y_delta = price_eur_mwh - previous_known_curve_same_local_hour_price
```

Predicted price:

```python
p = previous_known_curve_same_local_hour_price + predicted_delta
```

Keep a direct-price model only as a benchmark:

```text
lgbm_direct_price
```

### 9.4 Quantile sweep

Central candidate quantiles:

```text
0.40
0.42
0.43
0.44
0.45
0.46
0.48
0.50
```

Tail quantiles:

```text
0.025
0.975
```

The submitted central column is named `p50`, but the selected central model may be `q_star != 0.50` because the official loss uses `q=0.45`.

### 9.5 Hyperparameter grid

Initial grid:

```yaml
num_leaves: [15, 31, 63]
learning_rate: [0.02, 0.04, 0.06]
n_estimators: [300, 800, 1500]
min_child_samples: [20, 50, 100]
subsample: [0.8, 1.0]
colsample_bytree: [0.7, 0.9, 1.0]
reg_alpha: [0.0, 0.1, 1.0]
reg_lambda: [0.0, 0.1, 1.0, 5.0]
```

Keep the grid small enough for reliable automation. Early stopping should be used where possible.

### 9.6 Candidate feature sets

Run ablations only after baselines and first LightGBM pass are working.

```text
F0: calendar + price lags
F1: F0 + previous-known-curve features
F2: F1 + transition priors
F3: F2 + weather
F4: F3 + residual-load proxies
F5: F4 + fuel proxy
F6: F5 + regime flags/interactions
```

Expected outcome: F1/F2 should produce the largest jump; F3/F4 should improve hour shape; F5 may improve level.

### 9.7 Model outputs

```text
models/lgbm/de_lu_q*.txt
models/lgbm/es_q*.txt
models/lgbm/model_registry.json
experiments/results/lgbm_qsweep_leaderboard.csv
experiments/results/lgbm_feature_set_ablation.csv
experiments/results/lgbm_by_zone_hour_regime.csv
data/metadata/lgbm_training_report.json
```

---

## 10. Ensemble and Auto-Selection Plan

### 10.1 Candidate families

The selector may choose among:

```text
best_baseline
lgbm_delta
lgbm_direct_price
blend_baseline_lgbm_delta
pooled_lgbm_with_zone_indicator_optional
analog_blend_optional
```

Do not add CatBoost/XGBoost/deep learning unless the LightGBM and baseline stack is fully working and validated.

### 10.2 Blends

Evaluate simple convex blends:

```python
p = w * lgbm_prediction + (1 - w) * baseline_prediction
```

Candidate weights:

```text
0.00
0.25
0.50
0.75
1.00
```

Select per zone if validation supports it.

### 10.3 Selection objective

Use official asymmetric loss at q=0.45.

Weighted validation score:

```text
score = 0.50 * score_recent_spring_mondays
      + 0.30 * score_recent_mondays
      + 0.20 * score_rolling_all_days
```

Tie-breakers:

1. Better recent spring Monday score.
2. Lower overprediction penalty.
3. Lower absolute bias.
4. Simpler model.
5. More stable hour-by-hour shape.

### 10.4 Acceptance criteria for a complex model

Use LightGBM or ensemble only if it satisfies:

```text
beats best transition baseline on weighted validation
no material degradation in either zone
no severe degradation in solar-midday/evening-ramp slices
reasonable p50 curve shape for evaluation day
stable feature importance
passes all leakage and schema tests
```

If these do not hold, ship the best baseline.

### 10.5 Auto-selector outputs

Implement:

```text
src/scripts/19_select_final_model.py
```

Outputs:

```text
models/final/model_selection_report.json
experiments/results/final_model_leaderboard.csv
experiments/results/final_model_by_slice.csv
outputs/final/model_selection_summary.md
```

---

## 11. Prediction Interval Plan

### 11.1 Primary interval method

Use quantile models:

```text
p025 = q0.025 prediction
p50  = selected central prediction q_star
p975 = q0.975 prediction
```

If the central model is a blend, either:

1. blend quantile outputs with the same blend weight, or
2. use residual-volatility intervals around the selected central forecast.

Choose the method with better validation coverage and more stable intervals.

### 11.2 Calibration

Calibrate intervals by zone and hour block:

```text
night
morning ramp
solar noon
afternoon
evening ramp
late evening
```

Report empirical coverage of the 95% interval:

```text
coverage_all
coverage_de_lu
coverage_es
coverage_by_hour_block
coverage_by_regime
```

### 11.3 Interval repair

Always repair quantile crossing:

```python
p025 = np.minimum(p025, p50)
p975 = np.maximum(p975, p50)
```

If width is implausibly narrow, apply minimum width based on recent residual volatility.

### 11.4 Regime widening

Widen intervals for:

```text
negative-price risk
solar cannibalization
high wind / low residual load
high residual load / scarcity
recent high volatility
weather forecast uncertainty if available
```

Primary score ignores intervals, so interval work must not destabilize the central forecast.

---

## 12. Validation Framework

Implement:

```text
src/validation/scoring.py
src/validation/folds.py
src/validation/slices.py
src/scripts/20_run_validation_report.py
```

### 12.1 Official scoring function

```python
def scoring_loss(y_true, y_pred, q=0.45):
    r = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(np.where(r >= 0, q * r, (q - 1) * r)))
```

Overestimation is penalized more strongly than underestimation. This justifies a slightly conservative central forecast.

### 12.2 Validation folds

Required folds:

```text
recent_spring_mondays
recent_mondays
all_mondays
rolling_all_days
last_30_days_if_available
```

### 12.3 Regime slices

Required score slices:

```text
all
DE-LU only
ES only
hour_of_day
morning_ramp
solar_noon
evening_ramp
low_residual_load
high_residual_load
high_wind
high_solar
negative_price_actual
negative_price_risk
recent_high_volatility
```

### 12.4 Required metrics

```text
pinball_q045
MAE
RMSE
bias
mean_overprediction
mean_underprediction
overprediction_frequency
underprediction_frequency
p025_p975_coverage
mean_interval_width
```

### 12.5 Validation report outputs

```text
experiments/results/validation_summary.csv
experiments/results/validation_by_zone.csv
experiments/results/validation_by_hour.csv
experiments/results/validation_by_regime.csv
outputs/reports/validation_report.md
outputs/reports/validation_plots/*.png
```

---

## 13. Automated Development Contract for Codex

Codex should execute the project as a sequence of gated tasks. Each task must produce code, tests, reports, and a clean git diff. It must not silently skip tests.

### 13.1 General rules

Codex must:

```text
read this plan first
inspect existing repository structure before writing code
reuse existing scripts where possible
create small composable modules
write tests for every core transformation
preserve existing data files
never call live APIs in final notebook code
never include Electricity Maps in final model matrices
never modify final predictions without running validator
always preserve a valid fallback submission
```

Codex must not:

```text
invent unavailable columns
use target-day actuals
mix local and UTC timestamps without explicit conversion
change feature vocabulary by zone
optimize directly on the official unknown target
build deep learning before baselines and LightGBM are working
hide failed tests
commit large unnecessary raw files
```

### 13.2 Recommended repository structure

```text
Spikr/
  master_plan_v0.md
  pyproject.toml or requirements.txt
  data/
  data_raw/
  data_raw_audit/
  notebooks/
    Spikr_model.ipynb
  src/
    config.py
    io/
      paths.py
      data_loaders.py
    features/
      calendar.py
      price_lags.py
      previous_known_curve.py
      transition_priors.py
      weather_proxies.py
      fuel.py
      regimes.py
      build_matrix.py
    models/
      baselines.py
      lgbm_quantile.py
      ensembles.py
      long_term.py
    validation/
      scoring.py
      folds.py
      slices.py
      checks.py
      submission.py
    reporting/
      plots.py
      model_cards.py
      notebook_assets.py
    scripts/
      16_build_historical_model_matrices.py
      17_train_baselines.py
      18_train_lgbm_qsweep.py
      19_select_final_model.py
      20_run_validation_report.py
      21_predict_eval_window.py
      22_build_long_term_demo.py
      23_build_submission_package.py
  tests/
    test_timestamp_grid.py
    test_submission_schema.py
    test_leakage_checks.py
    test_feature_vocabulary.py
    test_previous_known_curve.py
    test_transition_priors.py
    test_model_matrix.py
    test_scoring.py
    test_no_private_data.py
  experiments/
    results/
  models/
  outputs/
    fallback/
    final/
    reports/
```

### 13.3 Autonomous task sequence

#### Task 0 — Repo audit

Actions:

```text
list existing files
identify existing scripts and tests
identify missing modules relative to this plan
write outputs/reports/repo_audit.md
```

Gate:

```text
repo audit exists
no destructive changes made
```

#### Task 1 — Configuration and constants

Implement:

```text
src/config.py
```

Constants:

```python
TEAM_NAME = "Spikr"
AS_OF_UTC = "2026-05-09T21:59:00Z"
EVAL_START_UTC = "2026-05-11T00:00:00Z"
EVAL_END_UTC = "2026-05-11T23:00:00Z"
ZONES = ["DE-LU", "ES"]
CENTRAL_QUANTILES = [0.40, 0.42, 0.43, 0.44, 0.45, 0.46, 0.48, 0.50]
TAIL_QUANTILES = [0.025, 0.975]
SCORING_Q = 0.45
SUBMISSION_TIMESTAMP_MODE = "statement_cest"
```

Gate:

```text
config imports successfully
all downstream scripts use config rather than hard-coded dates
```

#### Task 2 — Submission validator

Implement:

```text
src/validation/submission.py
src/scripts/validate_submission.py
```

Checks:

```text
exact columns
exact 24 rows
no NaNs
numeric forecast columns
monotonic hourly timestamps
no duplicates
interval ordering
timestamp grid matches selected mode
UTC-equivalent grid report
```

Gate:

```text
sample-compatible file validates under sample_offset_compat
statement CEST file validates under statement_cest
invalid files fail tests
```

#### Task 3 — Data loaders and source exclusion check

Implement:

```text
src/io/data_loaders.py
src/validation/checks.py
```

Checks:

```text
required clean files exist
required columns exist
no Electricity Maps paths or columns enter final matrix
prices have no duplicate zone/timestamp
weather has no duplicate zone/timestamp
fuel availability column exists or is derived conservatively
```

Gate:

```text
pytest tests for loaders pass
source exclusion report exists
```

#### Task 4 — Feature modules

Implement:

```text
src/features/calendar.py
src/features/price_lags.py
src/features/previous_known_curve.py
src/features/transition_priors.py
src/features/weather_proxies.py
src/features/fuel.py
src/features/regimes.py
```

Gate:

```text
unit tests pass
features are identical across zones
no mandatory feature has unexpected NaNs after preprocessing
```

#### Task 5 — Historical matrices

Implement and run:

```bash
python -m src.scripts.16_build_historical_model_matrices
```

Gate:

```text
model matrices exist
>500 training rows per zone if data supports it
eval matrices have exactly 24 rows
all feature columns match by zone
model_matrix_report.json exists
leakage checks pass
```

#### Task 6 — Baselines

Implement and run:

```bash
python -m src.scripts.17_train_baselines
```

Gate:

```text
baseline leaderboard exists
best valid fallback submission exists
baseline score better than trivial constant mean
fallback validates
```

#### Task 7 — LightGBM q-sweep

Implement and run:

```bash
python -m src.scripts.18_train_lgbm_qsweep
```

Gate:

```text
q-sweep leaderboard exists
models saved
feature importances saved
no zone has missing prediction rows
q_star candidates scored under official loss
```

#### Task 8 — Final model selection

Implement and run:

```bash
python -m src.scripts.19_select_final_model
```

Gate:

```text
winner selected per zone
selector explains why
complex model beats baseline or baseline retained
model_selection_report.json exists
```

#### Task 9 — Evaluation prediction generation

Implement and run:

```bash
python -m src.scripts.21_predict_eval_window
```

Gate:

```text
all three prediction timestamp-mode files exist
primary Spikr_predictions.csv validates
fallback still exists
prediction report exists
```

#### Task 10 — Validation and analysis report

Run:

```bash
python -m src.scripts.20_run_validation_report
```

Gate:

```text
validation_report.md exists
plots exist
cross-zone analysis exists
risk register updated
```

#### Task 11 — Long-term demo

Implement and run:

```bash
python -m src.scripts.22_build_long_term_demo
```

Gate:

```text
2-year hourly demo or sampled long-term forecast exists
long-term intervals widen with horizon
long-term model does not affect official 24h forecast
```

#### Task 12 — Notebook assembly

Create:

```text
notebooks/Spikr_model.ipynb
```

Gate:

```text
notebook reads only data/
notebook can execute top-to-bottom offline
notebook includes methodology and cross-zone explanation
notebook reproduces final predictions
```

#### Task 13 — Packaging

Run:

```bash
python -m src.scripts.23_build_submission_package
```

Gate:

```text
outputs/final/Spikr_submission.zip exists
zip contains exactly required top-level deliverables
prediction CSV validates after unzipping
data zip includes README.txt or README_DATA.md
notebook path is correct
```

---

## 14. Auto-Improve Loop

Automation should improve only after the valid baseline and first valid LightGBM run exist.

### 14.1 Improvement order

```text
1. Fix data/matrix/test failures.
2. Strengthen previous-known-curve and transition-prior features.
3. Run q-star selection by zone.
4. Try simple baseline-LightGBM blends.
5. Run feature ablations F0–F6.
6. Calibrate intervals.
7. Add optional pooled model only if time remains.
8. Polish notebook narrative and plots.
```

### 14.2 Stop conditions

Stop experimentation and package if any condition holds:

```text
submission deadline risk is high
current model is valid and stable
new experiments do not improve weighted validation by at least 1%
new experiments improve one zone but materially damage the other
model behavior becomes hard to explain
```

### 14.3 Guardrails

Every improve iteration must:

```text
run tests
run submission validator
compare against current fallback
write experiment report
preserve previous best artifact
```

No improvement is accepted without a measurable validation gain or a clear robustness gain.

---

## 15. Testing Plan

### 15.1 Unit tests

Required tests:

```text
test_scoring.py
    scoring_loss matches hand-computed examples
    q=0.45 penalizes overprediction more than underprediction

test_timestamp_grid.py
    statement CEST mode has +02 timestamps
    sample-compatible mode has +01 timestamps
    both have 24 rows and hourly monotonic strings
    internal UTC grid is unchanged

test_submission_schema.py
    exact column order enforced
    no missing values enforced
    interval ordering enforced

test_feature_vocabulary.py
    DE-LU and ES feature columns match exactly
    no zone-specific-only features allowed

test_leakage_checks.py
    rows with available_at_utc after as_of fail
    future-valid forecast issued before cutoff passes

test_previous_known_curve.py
    selected curve is legal before as_of
    missing curve falls back with availability flag

test_transition_priors.py
    priors use only historical analogs known at simulated cutoff

test_no_private_data.py
    Electricity Maps does not appear in final paths, columns, metadata, or matrices
```

### 15.2 Integration tests

```text
build tiny synthetic matrix
train baseline on synthetic matrix
train minimal LightGBM if dependency available
run selector
produce 24-row prediction file
validate output
```

### 15.3 Notebook smoke test

Run notebook execution check if feasible:

```bash
jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb --output /tmp/Spikr_model_executed.ipynb
```

If full execution is too slow, provide a documented smoke mode:

```python
FAST_MODE = True
```

but final reproducibility should use full mode.

---

## 16. Reporting and Notebook Requirements

### 16.1 Notebook sections

The notebook must include:

```text
1. Methodology overview
2. Challenge interpretation and timestamp ambiguity
3. Data source stack and legal/offline policy
4. Data loading from data/ only
5. Leakage-control policy using available_at_utc
6. Same-feature-vocabulary proof
7. DE-LU vs ES exploratory comparison
8. Feature engineering
9. Baselines and why they matter
10. LightGBM quantile delta model
11. Validation design and q-star selection
12. Ensemble/fallback selection
13. Prediction intervals and calibration
14. Cross-zone feature interpretation
15. Horizon-aware forecasting architecture
16. Long-term two-year demonstration
17. Evaluation-window prediction generation
18. CSV validation and final artifact paths
19. Limitations and risk register
```

### 16.2 Required plots

```text
final 24-hour DE-LU forecast with p025/p50/p975
final 24-hour ES forecast with p025/p50/p975
previous-known curve vs final forecast by zone
average hourly profile by zone
recent Monday profile comparison by zone
negative price frequency by zone and hour
solar-midday behavior comparison
ES evening-ramp behavior
q-sweep validation curve
baseline vs LightGBM leaderboard
feature importance by zone
long-term forecast demo with widening bands
```

### 16.3 Required tables

```text
data source table
feature family table
validation leaderboard
zone-specific q_star selection table
baseline comparison table
feature-set ablation table
regime-slice performance table
model selection table
risk register
```

### 16.4 Cross-zone explanation requirements

The notebook must explicitly answer:

```text
Which features dominate DE-LU?
Which features dominate ES?
Where do the models agree?
Where do they diverge?
Why is the same feature vocabulary still economically meaningful?
What is missing, especially for ES hydro state?
Why is the central forecast slightly conservative under q=0.45?
```

---

## 17. Prediction Generation Details

### 17.1 Official output schema

```csv
timestamp,DE-LU p025,DE-LU p50,DE-LU p975,ES p025,ES p50,ES p975
```

### 17.2 Internal prediction table

Canonical internal table should use:

```text
timestamp_utc
zone
p025
p50
p975
model_name
q_star
prediction_generated_at_utc
as_of_utc
```

Then pivot to official wide CSV.

### 17.3 Value checks

The validator should warn, but not necessarily fail, on implausible values:

```text
p50 < -200 EUR/MWh
p50 > 500 EUR/MWh
p975 - p025 > 500 EUR/MWh
flat forecast across all 24 hours
DE-LU and ES identical p50 curves
```

Fail only on schema, missing, interval, timestamp, or leakage errors.

### 17.4 Rounding

Use stable numeric formatting:

```python
round(value, 2)
```

Do not round internal training predictions before scoring.

---

## 18. Packaging Plan

### 18.1 Prediction files

Primary:

```text
outputs/final/Spikr_predictions.csv
```

Additional timestamp-risk copies:

```text
outputs/final/Spikr_predictions_statement_cest.csv
outputs/final/Spikr_predictions_sample_offset_compat.csv
```

Only the primary file goes into the official top-level archive unless a final decision is made to include explanatory extras elsewhere.

### 18.2 Data zip

Create:

```text
outputs/final/Spikr_data.zip
```

Include:

```text
data/prices.parquet
data/weather.parquet
data/fuel_features.parquet
data/feature_store_de_lu.parquet
data/feature_store_es.parquet
data/model_matrix_all_days_de_lu.parquet if used by notebook
data/model_matrix_all_days_es.parquet if used by notebook
data/model_matrix_mondays_de_lu.parquet if used by notebook
data/model_matrix_mondays_es.parquet if used by notebook
data/eval_features_de_lu.parquet
data/eval_features_es.parquet
data/long_term_ember.parquet if used by notebook
data/long_term_eurostat.parquet if used by notebook
data/long_term_scenario_inputs.parquet if used by notebook
data/README_DATA.md
data/metadata/*.csv
data/metadata/*.json if used
```

Do not include:

```text
Electricity Maps
unneeded raw archives
private benchmark files
large ERAA ZIPs unless directly used by notebook
API credentials
.env
```

### 18.3 Final submission zip

Create:

```text
outputs/final/Spikr_submission.zip
```

Contents:

```text
Spikr_predictions.csv
Spikr_model.ipynb
Spikr_data.zip
```

Validate after unzip.

---

## 19. Final Refresh Protocol

The current `prices.parquet` date range appears to end before the final legal cutoff. The latest legal known DAA curve is likely a high-value feature. Therefore, the pipeline must run a final refresh if allowed and already supported by the repo.

### 19.1 Final refresh commands

```bash
cd ~/Electricity_Price/Spikr
set -a
source .env
set +a

python -m src.scripts.06_api_audit_and_snapshot \
  --mode final-refresh \
  --as-of-utc 2026-05-09T21:59:00Z

python -m src.scripts.03_clean_selected_sources
python -m src.scripts.04_build_feature_store
python -m src.scripts.05_validate_data
python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.18_train_lgbm_qsweep
python -m src.scripts.19_select_final_model
python -m src.scripts.21_predict_eval_window
python -m src.scripts.validate_submission outputs/final/Spikr_predictions.csv
python -m src.scripts.23_build_submission_package
```

If final refresh fails, continue with the latest validated offline data and log the limitation in:

```text
outputs/final/final_refresh_report.md
```

### 19.2 Required latest-known-curve report

Before final prediction, generate:

```text
outputs/final/latest_known_curve_report.json
```

Required fields:

```text
zone
latest_price_timestamp_utc_in_prices_file
latest_legal_delivery_curve_used
previous_known_curve_available_at_utc
row_count_in_curve
missing_hours
whether_curve_reaches_expected_legal_latest_date
```

This report is a hard gate because previous-known-curve features are central to the forecast.

---

## 20. Risk Register

| Risk | Impact | Mitigation |
|---|---:|---|
| Wrong timestamp offset | catastrophic | generate both timestamp modes; validate internal UTC grid; document final choice |
| Target leakage | catastrophic | `available_at_utc <= as_of_utc` checks; tests; reports |
| Latest legal known curve missing | very high | final refresh; latest-known-curve report; fallback baseline |
| Model overfits all days but fails Mondays | high | validation weighted toward spring/recent Mondays |
| LightGBM worse than transition baseline | high | auto-selector can ship baseline or blend |
| Same-feature-vocabulary violation | high | assertion and tests |
| Local Tuesday tail mishandled | high | explicit tail flag and lag tests |
| Weather reanalysis leakage | high | use forecast snapshot availability, not future observed weather |
| ES hydro state missing | medium | acknowledge limitation; use weak weather proxies only |
| Quantile crossing | medium | interval repair |
| Intervals too narrow/wide | low for primary score, medium qualitative | empirical calibration by zone/hour block |
| Long-term module overbuilt | medium | time-box; keep structural and separate |
| Notebook not reproducible | high | offline `/data` only; nbconvert execution test |
| Data zip too large or includes private data | high | packaging allowlist; no `.env`; no Electricity Maps |
| Automation churn near deadline | high | stop conditions and fallback lock |

---

## 21. Go / No-Go Gates

### Gate A — Data surface

Current status: passed, subject to latest-price refresh check.

```text
[x] clean data exists
[x] catalog exists
[x] usability matrix exists
[x] feature stores have 24 eval rows
[x] no blocking catalog issues
[ ] latest legal known curve verified after final refresh
```

### Gate B — Matrix

```text
[ ] historical matrices exist
[ ] >500 rows per zone if feasible
[ ] labels finite
[ ] feature columns match exactly
[ ] leakage checks pass
[ ] eval features exactly 24 rows
```

### Gate C — Baseline

```text
[ ] baselines trained
[ ] baseline leaderboard exists
[ ] best baseline chosen
[ ] valid fallback CSV created
```

### Gate D — Model

```text
[ ] LightGBM q-sweep complete
[ ] q_star selected per zone
[ ] model or blend beats baseline, or baseline retained
[ ] interval method chosen
[ ] validation report complete
```

### Gate E — Notebook

```text
[ ] notebook generated
[ ] notebook reads only data/
[ ] notebook reproduces predictions
[ ] cross-zone explanation included
[ ] long-term demo included
```

### Gate F — Submission

```text
[ ] primary CSV validates
[ ] timestamp-mode report exists
[ ] data zip validates
[ ] final submission zip validates after unzip
[ ] fallback file preserved
```

---

## 22. Command Cheat Sheet

### 22.1 Full automated run

```bash
cd ~/Electricity_Price/Spikr

python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.18_train_lgbm_qsweep
python -m src.scripts.19_select_final_model
python -m src.scripts.20_run_validation_report
python -m src.scripts.21_predict_eval_window
python -m src.scripts.22_build_long_term_demo
python -m src.scripts.23_build_submission_package
pytest -q
```

### 22.2 Validate only

```bash
python -m src.scripts.validate_submission outputs/final/Spikr_predictions.csv
pytest -q tests/test_submission_schema.py tests/test_timestamp_grid.py tests/test_leakage_checks.py
```

### 22.3 Fast fallback run

```bash
python -m src.scripts.16_build_historical_model_matrices
python -m src.scripts.17_train_baselines
python -m src.scripts.21_predict_eval_window --model best_baseline
python -m src.scripts.validate_submission outputs/final/Spikr_predictions.csv
```

### 22.4 Notebook execution test

```bash
jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output outputs/final/Spikr_model_executed.ipynb
```

---

## 23. Codex Prompt Blocks

Use these prompt blocks sequentially. Do not ask Codex to do everything at once if the repository is unstable.

### Prompt 1 — audit and plan implementation

```text
Read master_plan_v0.md. Audit the repository structure and existing scripts. Create outputs/reports/repo_audit.md listing what already exists, what is missing, and which files you will add. Do not modify data files. Then implement only the configuration constants and submission validator with tests. Run pytest for the new tests and report results.
```

### Prompt 2 — feature and matrix builder

```text
Using master_plan_v0.md as the contract, implement leakage-safe feature modules and the historical model matrix builder. Use only data/ files. Enforce identical feature columns for DE-LU and ES. Add tests for timestamp handling, previous-known-curve selection, transition priors, and no target leakage. Produce model_matrix_report.json. Run pytest.
```

### Prompt 3 — baselines and fallback

```text
Implement all baseline models described in master_plan_v0.md. Train them on the historical matrices, score them using q=0.45 asymmetric pinball loss, create baseline leaderboards, select the best fallback, and generate a valid 24-row fallback prediction CSV. Run the submission validator and tests.
```

### Prompt 4 — LightGBM q-sweep and selection

```text
Implement the LightGBM quantile delta model, q-star sweep, feature-set ablations F0-F6, and model selector. Compare against the best transition baseline using recent spring Mondays, recent Mondays, and rolling all-days validation. Select per-zone final models or fallback if LightGBM does not beat baseline. Save model_selection_report.json and validation leaderboards. Run tests.
```

### Prompt 5 — intervals, reports, and final prediction

```text
Implement interval generation, quantile crossing repair, interval calibration reports, and final evaluation-window prediction generation. Generate statement_cest and sample_offset_compat timestamp files. Validate all files. Preserve fallback. Produce prediction_report.md and timestamp_mode_report.json.
```

### Prompt 6 — notebook and packaging

```text
Create notebooks/Spikr_model.ipynb that runs offline from data/ only and reproduces the final predictions. Include methodology, EDA, validation, cross-zone comparison, feature importance, long-term demo, and final CSV validation. Build Spikr_data.zip and Spikr_submission.zip. Validate the unzipped archive.
```

---

## 24. Final Recommendation

The project should now move from data acquisition to automated model-matrix construction, baseline validation, quantile modeling, model selection, and packaging.

The highest-leverage modeling idea is:

```text
predict the transition delta from the latest legal known DAA curve into the Monday evaluation curve
```

The highest-leverage engineering idea is:

```text
make every step reproducible, tested, and guarded by leakage/timestamp/submission validators
```

The highest-leverage research narrative is:

```text
DE-LU and ES share physical drivers but have different market response functions.
DE-LU is more wind/interconnection/negative-price sensitive.
ES is more solar/evening-ramp/gas/hydro-state sensitive.
The models use the same feature vocabulary but learn different elasticities.
```

The most likely ways to lose are:

```text
timezone error
leakage
missing latest known curve
failing to beat the transition baseline
overbuilding long-term methods before the 24-hour forecast is valid
```

Therefore, the autonomous pipeline must always prefer a valid, leakage-safe, well-validated simple forecast over an impressive but unstable complex model.
