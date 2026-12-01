# Data

Source: **CDC Diabetes Health Indicators**, UCI Machine Learning Repository, dataset id **891** (derived from the CDC BRFSS 2015 survey).
Task file loaded by `src/data.py`:

1. Automatic: first call of `load_raw()` downloads it with `ucimlrepo` and caches `data/cdc_diabetes_health_indicators.csv`.
2. Manual fallback (no internet / UCI down): download `diabetes_binary_health_indicators_BRFSS2015.csv` (Kaggle: "Diabetes Health Indicators Dataset" by Alex Teboul) and put it in `data/`. The code picks it up automatically.

The CSV is git-ignored — do not commit it. Target column: `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes). 21 predictors, see `src/schema.py`.
