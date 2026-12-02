"""Association rules (optional expert module). Owner: Yusra.
Binarise indicators -> FP-Growth -> rules -> keep rules whose consequent is diabetes."""
from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.schema import TARGET


def binarise(df: pd.DataFrame) -> pd.DataFrame:
    b = pd.DataFrame({
        "HighBP": df.HighBP == 1, "HighChol": df.HighChol == 1, "Obese(BMI>=30)": df.BMI >= 30,
        "Smoker": df.Smoker == 1, "NotPhysActive": df.PhysActivity == 0, "HeartDisease": df.HeartDiseaseorAttack == 1,
        "Stroke": df.Stroke == 1, "Age>=55": df.Age >= 8, "PoorGenHealth": df.GenHlth >= 4,
        "DiffWalking": df.DiffWalk == 1, "LowIncome(<=3)": df.Income <= 3, "NoVeggies": df.Veggies == 0,
        "Diabetes": df[TARGET] == 1})
    return b


def mine_rules(df: pd.DataFrame, min_support: float = 0.03, min_confidence: float = 0.3, min_lift: float = 1.2,
               max_len: int = 4, top: int = 15) -> pd.DataFrame:
    """Rules of the form {risk factors} -> {Diabetes}. Lift > 1 means the factors raise the diabetes rate vs average."""
    b = binarise(df)
    fi = fpgrowth(b, min_support=min_support, use_colnames=True, max_len=max_len)
    r = association_rules(fi, metric="confidence", min_threshold=min_confidence)
    r = r[r.consequents.apply(lambda s: s == frozenset({"Diabetes"})) & ~r.antecedents.apply(lambda s: "Diabetes" in s)]
    r = r[r.lift >= min_lift].sort_values(["lift", "confidence"], ascending=False).head(top).copy()
    r["rule"] = r.antecedents.apply(lambda s: " + ".join(sorted(s))) + "  =>  Diabetes"
    return r[["rule", "support", "confidence", "lift"]].round(3).reset_index(drop=True)
