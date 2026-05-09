# Notebook Execution Report

Generated: 2026-05-10T01:42:53+02:00

## Notebook

- Notebook under test: `notebooks/Spikr_model.ipynb`
- Execution environment: conda `elec` (`/home/haizhe/conda/envs/elec/bin/python`)
- Nbconvert version: 7.17.1
- Executed nbconvert command:

```bash
conda run -n elec jupyter nbconvert --to notebook --execute notebooks/Spikr_model.ipynb \
  --output-dir outputs/final --output Spikr_model_executed.ipynb
```

## Execution Result

Nbconvert completed successfully:

```text
[NbConvertApp] Converting notebook notebooks/Spikr_model.ipynb to notebook
[NbConvertApp] Writing 803729 bytes to outputs/final/Spikr_model_executed.ipynb
```

The executed notebook has 36 cells and no error outputs. It loaded local data, validated feature vocabulary, produced plots, validated `outputs/final/Spikr_predictions.csv`, reproduced the final CSV in memory from frozen eval predictions plus the selected-model report, and confirmed exact equality with `data/final_prediction_snapshot.csv`.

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
1fee2101149c774c012b61fcf7f554b5b90a24d6c5f9a74318b739b949e04c41  outputs/final/Spikr_model_executed.ipynb
```
