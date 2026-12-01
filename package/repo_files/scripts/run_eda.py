"""Generate all EDA figures + data-quality numbers in one go. Owner: Yusra.
    python -m scripts.run_eda
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import eda, leakage
from src.data import ROOT, cleaning_report, load_clean, load_raw

if __name__ == "__main__":
    raw = load_raw()
    rep = cleaning_report(raw)
    df = load_clean()
    rep["rows_after_cleaning"] = len(df)
    print(json.dumps(rep, indent=2))
    for fn in (eda.class_balance, eda.correlation_heatmap, eda.rate_by_age, eda.rate_by_bmi, eda.rate_by_income,
               eda.binary_rates, eda.numeric_distributions):
        fn(df)
    print(eda.target_correlations(df).head(10))
    print(eda.outlier_summary(df))
    audit = {t: leakage.run_all_checks(t) for t in ("q1", "q3")}
    out = ROOT / "outputs"
    (out / "data_quality_report.json").write_text(json.dumps({"cleaning": rep, "leakage": audit}, indent=2, default=str))
    print("saved figures/eda/* and outputs/data_quality_report.json")
