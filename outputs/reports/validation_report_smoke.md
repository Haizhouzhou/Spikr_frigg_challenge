# Validation Report

Smoke run: True

## Gates

- Final prediction file exists: True
- Baseline leaderboard rows: 12
- LightGBM leaderboard rows: 1
- Final selector rows: 3
- Plot files: 5

## Selected Models

- DE-LU: baseline / B0_168h_seasonal_naive / score 16.4609
- ES: baseline / B0_168h_seasonal_naive / score 7.2178

## Leakage Controls

- Matrix builder enforces identical feature columns by zone.
- Feature availability is bounded by each simulated as-of timestamp.
- Electricity Maps is excluded by source/path checks and packaging allowlist.
- Sample-offset timestamp export is generated only as a string-compatibility copy; values are not shifted.
