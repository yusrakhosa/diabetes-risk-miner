"""EDA helpers (figures for the report). Owner: Yusra. Every function returns a matplotlib Figure and optionally saves it."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.schema import AGE_LABELS, FEATURES, TARGET

FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "eda"


def _save(fig, name):
    if name:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    return fig


def class_balance(df, save="class_balance.png"):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    vc = df[TARGET].value_counts(normalize=True).sort_index() * 100
    ax.bar(["No diabetes (0)", "Prediabetes/diabetes (1)"], vc.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(vc.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center")
    ax.set_ylabel("% of people"); ax.set_title("Class balance")
    return _save(fig, save)


def correlation_heatmap(df, save="correlation_heatmap.png"):
    """Spearman correlation (suitable for binary + ordinal + numeric columns)."""
    corr = df[FEATURES + [TARGET]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, square=True, cbar_kws={"shrink": 0.7})
    ax.set_title("Spearman correlation")
    return _save(fig, save)


def target_correlations(df) -> pd.Series:
    return df[FEATURES].corrwith(df[TARGET], method="spearman").sort_values(key=np.abs, ascending=False)


def rate_by_age(df, save="rate_by_age.png"):
    r = df.groupby("Age")[TARGET].mean().mul(100).rename(index=AGE_LABELS)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    r.plot.bar(ax=ax, color="#C44E52"); ax.set_ylabel("diabetes rate (%)"); ax.set_title("Diabetes rate by age group")
    return _save(fig, save)


def rate_by_bmi(df, save="rate_by_bmi.png"):
    bands = pd.cut(df["BMI"], [0, 18.5, 25, 30, 35, 40, 100], labels=["<18.5", "18.5-25", "25-30", "30-35", "35-40", "40+"])
    r = df.groupby(bands, observed=True)[TARGET].mean().mul(100)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    r.plot.bar(ax=ax, color="#C44E52"); ax.set_ylabel("diabetes rate (%)"); ax.set_title("Diabetes rate by BMI band")
    return _save(fig, save)


def rate_by_income(df, save="rate_by_income.png"):
    r = df.groupby("Income")[TARGET].mean().mul(100)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    r.plot.bar(ax=ax, color="#C44E52"); ax.set_ylabel("diabetes rate (%)"); ax.set_title("Diabetes rate by income band (1 low - 8 high)")
    return _save(fig, save)


def binary_rates(df, save="binary_feature_rates.png"):
    """Diabetes rate when a binary indicator is 1 vs 0."""
    bins = [f for f in FEATURES if df[f].nunique() == 2]
    rows = [{"feature": f, "rate_if_0": 100 * df.loc[df[f] == 0, TARGET].mean(), "rate_if_1": 100 * df.loc[df[f] == 1, TARGET].mean()} for f in bins]
    t = pd.DataFrame(rows).set_index("feature")
    t["diff"] = t.rate_if_1 - t.rate_if_0
    t = t.sort_values("diff")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(t.index, t["diff"], color=np.where(t["diff"] > 0, "#C44E52", "#4C72B0"))
    ax.set_xlabel("diabetes rate (indicator = 1) minus (indicator = 0), percentage points")
    ax.set_title("Association of each binary indicator with diabetes")
    return _save(fig, save)


def numeric_distributions(df, save="numeric_distributions.png"):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for a, c in zip(ax, ["BMI", "MentHlth", "PhysHlth"]):
        sns.histplot(df, x=c, hue=TARGET, bins=30, stat="density", common_norm=False, ax=a)
        a.set_title(c)
    fig.tight_layout()
    return _save(fig, save)


def outlier_summary(df) -> pd.DataFrame:
    """IQR-rule outlier counts for BMI (the only truly continuous variable). Report as observation: extreme BMI
    values are plausible people, so they are kept, not deleted."""
    q1, q3 = df["BMI"].quantile([0.25, 0.75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((df["BMI"] < lo) | (df["BMI"] > hi)).sum())
    return pd.DataFrame([{"variable": "BMI", "lower_fence": lo, "upper_fence": hi, "n_outliers": n, "pct": 100 * n / len(df)}])
