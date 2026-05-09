# Validation Report

Smoke run: False

## Gates

- Final prediction file exists: True
- Baseline leaderboard rows: 12
- LightGBM leaderboard rows: 140
- Final selector rows: 4
- Plot files: 5

## Selected Models

- DE-LU: lgbm_delta / de_lu_F5_q0_48_delta / score 13.1387
- DE-LU: baseline / B3_12w_transition_prior / score 16.9102
- ES: lgbm_delta / es_F3_q0_42_delta / score 6.4719
- ES: baseline / B4_robust_blended_transition_prior / score 8.5160

## Leakage Controls

- Matrix builder enforces identical feature columns by zone.
- Feature availability is bounded by each simulated as-of timestamp.
- Electricity Maps is excluded by source/path checks and packaging allowlist.
- Sample-offset timestamp export is generated only as a string-compatibility copy; values are not shifted.
