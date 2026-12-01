# Data & EDA (Yusra) — fill the [brackets] with YOUR results

## 1. Dataset
CDC Diabetes Health Indicators (UCI id 891), BRFSS 2015: [N] respondents, 21 indicators + binary target `Diabetes_binary`.
Run `python -m scripts.run_eda` and copy numbers from `outputs/data_quality_report.json`.

## 2. Data quality
| Check | Result | Decision |
|---|---|---|
| Missing values | [n] | [none to handle / how handled] |
| Exact duplicate rows | [n] ([pct]%) | dropped before splitting to avoid train/test leakage |
| Out-of-range values | [n] | [dropped / none] |
| BMI outliers (IQR rule) | [n] | kept — plausible values |

## 3. Class imbalance
[x]% positive vs [y]% negative → accuracy is misleading; we report macro-F1, ROC-AUC and PR-AUC; class weights inside CV; no resampling before the split.

## 4. EDA findings
Figures: `figures/eda/` (class balance, correlation heatmap, rate by age / BMI / income, binary-indicator effects, distributions).
- Strongest associations with the target (Spearman): [top 5 from `eda.target_correlations`].
- Age: [observation]. BMI: [observation]. Income/Education: [observation].

## 5. Leakage audit
Summarise `notebooks/A3_leakage_audit.ipynb`: target never in X; no single-feature AUC > 0.85; train/test twin rows [pct]%; scaling inside CV folds; threshold chosen on out-of-fold train predictions; test set used once; Q3 removes Stroke (and for the poor-health target also GenHlth/PhysHlth/MentHlth/DiffWalk).

## 6. Association rules (optional module)
Top rules from `outputs/rules/top_rules.csv` with support / confidence / lift and a plain-English reading of 2–3 of them.

## 7. Limitations
Self-reported, single survey year (2015), US only; binary target merges prediabetes and diabetes; cross-sectional (no time order), so associations are not causal.
