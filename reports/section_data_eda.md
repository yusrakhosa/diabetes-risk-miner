# Data & EDA (Yusra)

## 1. Dataset
CDC Diabetes Health Indicators (UCI id 891), BRFSS survey data: 253,680 respondents, 21 indicators + binary target `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes). Source: A1/A2 notebooks.

## 2. Data quality
| Check | Result | Decision |
|---|---|---|
| Missing values | 0 (every column has 253,680 non-null values; UCI metadata also says none) | none to handle |
| Exact duplicate rows | ≈24,206 (≈9.5%) — **confirm with `cleaning_report`**; derived from 253,680 raw rows vs 229,475 clean rows (inferred from the A3 test-set size of 45,895 = 20% split) | dropped before splitting to avoid train/test leakage |
| Out-of-range values | 0 — all columns sit inside their codebook ranges (binary 0–1, GenHlth 1–5, MentHlth/PhysHlth 0–30, Age 1–13, Education 1–6, Income 1–8) | none to drop |
| BMI outliers (IQR rule) | 9,847 (BMI range 12–98) | kept — plausible values |

Other IQR flags (not removed): GenHlth 12,081, MentHlth 36,208, PhysHlth 40,949. These are skewed survey scales (most people report 0 bad days), not errors.

## 3. Class imbalance
Raw data: 35,346 positive (13.93%) vs 218,334 negative (86.07%), about 1 : 6.2. After de-duplication the positive rate rises to about 15.3% (A4), so state which version a number refers to. Accuracy is misleading (always predicting "no diabetes" scores about 86%), so we report macro-F1, ROC-AUC and PR-AUC; class weights inside CV; no resampling before the split.

## 4. EDA findings
Figures: `figures/eda/` (class balance, correlation heatmap, rate by age / BMI / income, binary-indicator effects, distributions).
- Strongest associations with the target (Pearson, raw data): GenHlth (+0.29), HighBP (+0.26), DiffWalk (+0.22), BMI (+0.22), HighChol (+0.20). Next: Age (+0.18), HeartDiseaseorAttack (+0.18), PhysHlth (+0.17). Income is the strongest protective one (−0.16), then Education (−0.12) and PhysActivity (−0.12).
- Age: [TODO — print `df.groupby("Age")[target].mean()`; the saved output of A2 cell 11 shows only Income].
- BMI: [TODO — same problem; the BMI-bin rates were not displayed]. Correlation with the target is +0.22, and 9,847 BMI outliers are kept.
- Income: diabetes rate falls from 24.3% (lowest bracket, 1) and 26.2% (bracket 2) to 8.0% (highest bracket, 8), a roughly 3× gap. Education: correlation −0.12 (no per-level rates computed yet).
- Binary indicators (diabetes rate when 0 → 1): HighBP 6.0% → 24.4%; HighChol 8.0% → 22.0%; DiffWalk 10.5% → 30.7%; HeartDiseaseorAttack 12.0% → 33.0%; Stroke 13.2% → 31.8%; PhysActivity 21.1% → 11.6%.
- Caution: HvyAlcoholConsump (14.4% → 5.8%) and CholCheck (2.5% → 14.4%) look "protective" or odd but are not causal; heavy drinkers are a small, healthier-skewed group, and diabetics are more likely to have had a cholesterol check.

## 5. Leakage audit (A3)
- Target never in X (`target_in_features: false`, 21 features for Q1, 20 for Q3).
- No single-feature AUC > 0.85. The highest is GenHlth at 0.710, then HighBP 0.676, BMI 0.675, Age 0.640, HighChol 0.634.
- Train/test twin rows: 1.09% (502 of 45,895) for Q1 and 1.09% (499) for Q3 after de-duplication, versus 13.47% (6,836 of 50,736) if duplicates are kept — this is why de-duplication comes before the split.
- Q3 target is `HeartDiseaseorAttack`; Stroke is removed from X (diabetes status is kept as a baseline predictor).
- Scaling inside CV folds, threshold chosen on out-of-fold train predictions, test set used once: [TODO — not shown in the notebooks; verify in `src/models.py` and tick the checklist].
- Q3 poor-health target (also removing GenHlth/PhysHlth/MentHlth/DiffWalk): [TODO — A3 only audits the heart-disease target].

## 6. Association rules (A4)
FP-Growth on 13 binarised indicators; thresholds min support 0.03, min confidence 0.30, min lift 1.2; top 15 saved to `outputs/rules/top_rules.csv`. The baseline diabetes rate in the mined data is 15.3%.

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| HighBP + Obese(BMI≥30) + PoorGenHealth ⇒ Diabetes | 0.033 | 0.483 | 3.16 |
| HighBP + HighChol + PoorGenHealth ⇒ Diabetes | 0.038 | 0.451 | 2.95 |
| HighChol + PoorGenHealth ⇒ Diabetes | 0.045 | 0.404 | 2.64 |
| HighBP + HighChol + Obese(BMI≥30) ⇒ Diabetes | 0.051 | 0.399 | 2.61 |

Reading:
- People with high blood pressure, obesity and poor self-rated health make up 3.3% of respondents, and 48% of them have diabetes, about 3.2× the 15.3% average.
- High blood pressure + high cholesterol + obesity covers 5.1% of the population with a 39.9% diabetes rate (2.6× the average). It is the widest high-lift rule and uses only clinical risk factors.
- Rules show association, not causation. PoorGenHealth and DiffWalking may be consequences of diabetes as well as risk factors.

## 7. Limitations
Self-reported, single survey year, US only; binary target merges prediabetes and diabetes; cross-sectional (no time order), so associations are not causal. [TODO — check the survey year: your template says 2015, but UCI's metadata links to the BRFSS 2014 page.]
