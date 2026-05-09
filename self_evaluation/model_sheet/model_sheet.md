# Self-Evaluation Model Sheet

Run id: `20260508T012641Z`

## Selected Configs

- DE-LU: lgbm_delta `de_lu_F5_q0_48_delta` (F5, q=0.48)
- ES: lgbm_delta `es_F3_q0_42_delta` (F3, q=0.42)

## Weather Modes

- `strict_no_weather`: weather-derived columns are removed.
- `weather_archive_assumption`: forecast-like weather columns are retained with the archive assumption disclosed.

## Gates

- DE-LU / strict_no_weather / baseline_comparison: pass
- DE-LU / strict_no_weather / zone_robustness: pass
- DE-LU / strict_no_weather / overprediction_control: pass
- DE-LU / strict_no_weather / interval_coverage: pass
- DE-LU / strict_no_weather / key_regimes: pass
- DE-LU / strict_no_weather / analog_envelope_plausibility: pass
- DE-LU / strict_no_weather / leakage_failures: pass
- ES / strict_no_weather / baseline_comparison: pass
- ES / strict_no_weather / zone_robustness: pass
- ES / strict_no_weather / overprediction_control: pass
- ES / strict_no_weather / interval_coverage: pass
- ES / strict_no_weather / key_regimes: pass
- ES / strict_no_weather / analog_envelope_plausibility: pass
- ES / strict_no_weather / leakage_failures: pass
- DE-LU / weather_archive_assumption / baseline_comparison: pass
- DE-LU / weather_archive_assumption / zone_robustness: pass
- DE-LU / weather_archive_assumption / overprediction_control: pass
- DE-LU / weather_archive_assumption / interval_coverage: pass
- DE-LU / weather_archive_assumption / key_regimes: pass
- DE-LU / weather_archive_assumption / analog_envelope_plausibility: pass
- DE-LU / weather_archive_assumption / leakage_failures: pass
- ES / weather_archive_assumption / baseline_comparison: pass
- ES / weather_archive_assumption / zone_robustness: pass
- ES / weather_archive_assumption / overprediction_control: pass
- ES / weather_archive_assumption / interval_coverage: pass
- ES / weather_archive_assumption / key_regimes: pass
- ES / weather_archive_assumption / analog_envelope_plausibility: pass
- ES / weather_archive_assumption / leakage_failures: pass

Final recommendation: **KEEP_FINAL_LGBM_MODELS**
