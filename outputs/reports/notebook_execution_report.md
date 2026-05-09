# Notebook Execution Report

Generated: 2026-05-10T01:50:40+02:00

## Notebook

- Notebook under test: `notebooks/Spikr_model.ipynb`
- Execution environment: conda `elec` (`/home/haizhe/conda/envs/elec/bin/python`)
- Nbconvert version: 7.17.1
- Executed nbconvert commands:

```bash
conda run -n elec jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output-dir notebooks --output Spikr_model.rerun.ipynb
cp notebooks/Spikr_model.rerun.ipynb notebooks/Spikr_model.ipynb
cp notebooks/Spikr_model.rerun.ipynb outputs/final/Spikr_model_executed.ipynb

conda run -n elec jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output-dir outputs/final --output Spikr_model_executed.ipynb
```

## Execution Result

Nbconvert completed successfully:

```text
[NbConvertApp] Converting notebook notebooks/Spikr_model.ipynb to notebook
[NbConvertApp] Writing 803729 bytes to notebooks/Spikr_model.rerun.ipynb
```

The main notebook `notebooks/Spikr_model.ipynb` is now executed in place, so reviewers opening it directly see the rendered checkpoints, tables, PASS messages, and plots. The executed copy `outputs/final/Spikr_model_executed.ipynb` matches the main notebook. Both have 36 cells, 18 output-bearing code cells, and no error outputs.

The notebook loaded local data, validated feature vocabulary, produced plots, validated `outputs/final/Spikr_predictions.csv`, reproduced the final CSV in memory from frozen eval predictions plus the selected-model report, and confirmed exact equality with `data/final_prediction_snapshot.csv`.

No model retraining or final artifact regeneration ran in the notebook. The visible notebook output includes `RUN_FULL_TRAINING=False: q-sweep and final artifact regeneration are skipped.`

## Final CSV validation

Command:

```bash
conda run -n elec python -m src.validate_submission outputs/final/Spikr_predictions.csv
```

Result:

```text
valid submission: outputs/final/Spikr_predictions.csv
```

## Artifact integrity

Final package hashes after notebook work:

```text
895fd1ae1257c73da51d2bbb048171f0242fb7e4bc27910b8eb63650799ce4e4  outputs/final/Spikr_predictions.csv
9a962b1ca0c8a317f2c3c9ca2541a792250654867e75bd8e9b286fe4212aa740  outputs/final/Spikr_data.zip
4314259579c01e82de2b15291bedb9c184318b41f415ffe2819b2f3b4945cbbf  outputs/final/Spikr_submission.zip
29ea8b03ccf9c5b82cca9123fae8def84c2b0ee1eec8ea7caca02f0ff9a1b728  notebooks/Spikr_model.ipynb
29ea8b03ccf9c5b82cca9123fae8def84c2b0ee1eec8ea7caca02f0ff9a1b728  outputs/final/Spikr_model_executed.ipynb
```
