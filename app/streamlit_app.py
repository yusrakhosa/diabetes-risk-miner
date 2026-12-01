"""Diabetes Risk Miner - Streamlit dashboard. Owner: Faizan.

Run locally:   streamlit run app/streamlit_app.py
The app only LOADS saved artifacts from outputs/ (no training, no downloads at start-up):
    outputs/models/{q1_model,q3_model}.joblib, metrics.json, feature_importance_q1.csv     (Zafeer)
    outputs/clusters/{scaler,pca,kmeans}.joblib, cluster_profiles.csv, cluster_labels.csv,
    outputs/clusters/app_sample.csv.gz, outliers_summary.csv                               (Faizan)
    outputs/rules/top_rules.csv (optional)                                                  (Yusra)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.schema import AGE_LABELS, FEATURE_SCHEMA, FEATURES, TARGET

st.set_page_config(page_title="Diabetes Risk Miner", page_icon="🩺", layout="wide")
OUT = ROOT / "outputs"

DISCLAIMER = ("⚠️ Educational / exploratory tool trained on self-reported 2015 US survey data (CDC BRFSS). "
              "It is **not** a medical diagnosis or medical advice. Scores are associations, not causes.")


@st.cache_data(show_spinner=False)
def load_csv(rel):
    p = OUT / rel
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(show_spinner=False)
def load_obj(rel):
    p = OUT / rel
    return joblib.load(p) if p.exists() else None


def need(obj, what, how):
    if obj is None:
        st.warning(f"Missing **{what}**. {how}")
        st.stop()
    return obj


# ---------------------------------------------------------------- pages
def page_overview():
    st.header("Population overview")
    df = need(load_csv("clusters/app_sample.csv.gz"), "outputs/clusters/app_sample.csv.gz",
              "Run `python -m scripts.train_clusters` (Faizan) and commit the output.")
    c1, c2, c3 = st.columns(3)
    ages = c1.multiselect("Age group", list(AGE_LABELS.values()), default=[])
    sex = c2.selectbox("Sex", ["All", "Female", "Male"])
    bmi_lo, bmi_hi = c3.slider("BMI range", 12, 70, (12, 70))
    d = df.copy()
    d["Age group"] = d["Age"].map(AGE_LABELS)
    if ages:
        d = d[d["Age group"].isin(ages)]
    if sex != "All":
        d = d[d["Sex"] == (1 if sex == "Male" else 0)]
    d = d[(d["BMI"] >= bmi_lo) & (d["BMI"] <= bmi_hi)]
    if d.empty:
        st.info("No people match these filters.")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("People in view (sample)", f"{len(d):,}")
    m2.metric("Diabetes / prediabetes rate", f"{100 * d[TARGET].mean():.1f}%")
    m3.metric("Average BMI", f"{d['BMI'].mean():.1f}")
    by_age = d.groupby("Age")[TARGET].mean().mul(100).rename(index=AGE_LABELS).reset_index()
    by_age.columns = ["Age group", "Rate %"]
    st.plotly_chart(px.bar(by_age, x="Age group", y="Rate %", title="Diabetes rate by age group"))
    left, right = st.columns(2)
    d["BMI band"] = pd.cut(d["BMI"], [0, 18.5, 25, 30, 35, 100], labels=["<18.5", "18.5-25", "25-30", "30-35", "35+"])
    bb = d.groupby("BMI band", observed=True)[TARGET].mean().mul(100).reset_index()
    left.plotly_chart(px.bar(bb, x="BMI band", y=TARGET, labels={TARGET: "Rate %"}, title="By BMI band"))
    ib = d.groupby("Income")[TARGET].mean().mul(100).reset_index()
    right.plotly_chart(px.bar(ib, x="Income", y=TARGET, labels={TARGET: "Rate %"}, title="By income band (1 low - 8 high)"))
    st.caption("Based on a random sample of the cleaned dataset.")


def person_form(key="f"):
    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        spec = FEATURE_SCHEMA[f]
        with cols[i % 3]:
            if spec["type"] == "numeric":
                vals[f] = st.number_input(spec["label"], spec["min"], spec["max"], spec["default"], key=f"{key}{f}")
            else:
                codes = {int(k): v for k, v in spec["codes"].items()}
                vals[f] = st.selectbox(spec["label"], list(codes), index=list(codes).index(spec["default"]),
                                       format_func=lambda v, c=codes: c[v], key=f"{key}{f}")
    return pd.DataFrame([vals])[FEATURES]


def page_estimator():
    st.header("Risk estimator")
    st.caption(DISCLAIMER)
    bundle = need(load_obj("models/q1_model.joblib"), "outputs/models/q1_model.joblib",
                  "Zafeer: run `python -m scripts.train_models` and commit the output.")
    model, feats, thr = bundle["model"], bundle["features"], bundle["threshold"]
    row = person_form()
    if st.button("Estimate", type="primary"):
        score = float(model.predict_proba(row[feats])[:, 1][0])
        a, b = st.columns(2)
        a.metric("Model risk score", f"{score:.2f}", help="Raw model score, not a calibrated probability.")
        a.markdown(("🔴 **Above** the screening threshold" if score >= thr else "🟢 **Below** the screening threshold")
                   + f" ({thr:.2f}). This is a screening aid, not a diagnosis.")
        imp = load_csv("models/feature_importance_q1.csv")
        if imp is not None:
            b.write("Factors the model relies on most overall (global importance, not specific to this person):")
            b.dataframe(imp.head(6)[["feature", "importance"]], hide_index=True)
        sc, pca, km = (load_obj("clusters/scaler.joblib"), load_obj("clusters/pca.joblib"), load_obj("clusters/kmeans.joblib"))
        labels = load_csv("clusters/cluster_labels.csv")
        if None not in (sc, pca, km):
            cid = int(km.predict(pca.transform(sc.transform(row[FEATURES])))[0])
            name = labels.loc[labels.cluster == cid, "auto_name"].iloc[0] if labels is not None else f"Cluster {cid}"
            st.info(f"This profile is closest to **{name}**.")
        st.caption("Tip: the 'what-if' is simply changing an answer above and pressing Estimate again.")


def page_clusters():
    st.header("Patient health-profile clusters")
    prof = need(load_csv("clusters/cluster_profiles.csv"), "outputs/clusters/cluster_profiles.csv", "Run `python -m scripts.train_clusters`.")
    labels = load_csv("clusters/cluster_labels.csv")
    if labels is not None:
        for _, r in labels.iterrows():
            st.markdown(f"**{r['auto_name']}** — {r['description']}")
    st.subheader("Profile table")
    st.dataframe(prof[["cluster", "size_pct", "diabetes_rate", "BMI", "HighBP", "HighChol", "PhysActivity", "Smoker", "GenHlth", "Age", "Income"]],
                 hide_index=True)
    smp = load_csv("clusters/app_sample.csv.gz")
    if smp is not None:
        s = smp.sample(min(6000, len(smp)), random_state=1)
        st.plotly_chart(px.scatter(s, x="pc1", y="pc2", color=s["cluster"].astype(str), opacity=0.5,
                                   title="PCA projection (sample)", labels={"color": "cluster"}))
    st.plotly_chart(px.bar(prof, x="cluster", y="diabetes_rate", title="Diabetes rate by cluster"))
    out = load_csv("clusters/outliers_summary.csv")
    if out is not None:
        st.subheader("Unusual profiles (Isolation Forest)")
        st.dataframe(out, hide_index=True)
    st.caption(DISCLAIMER)


def page_performance():
    st.header("Model performance")
    p = OUT / "models" / "metrics.json"
    if not p.exists():
        need(None, "outputs/models/metrics.json", "Zafeer: run `python -m scripts.train_models`.")
    m = json.loads(p.read_text())
    for task, v in m.items():
        st.subheader(f"{task.upper()} — target: {v['target']} — model: {v['model']}")
        t = v["test"]
        c = st.columns(5)
        c[0].metric("Macro-F1", f"{t['macro_f1']:.3f}")
        c[1].metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        c[2].metric("PR-AUC", f"{t['pr_auc']:.3f}")
        c[3].metric("Recall (positive)", f"{t['recall_pos']:.3f}")
        c[4].metric("Precision (positive)", f"{t['precision_pos']:.3f}")
        cv = pd.DataFrame(v["cv"]).T[["macro_f1_mean", "roc_auc_mean", "pr_auc_mean"]].round(3)
        st.write("Cross-validation on the training set (baseline = always predict the majority class):")
        st.dataframe(cv)
    imp = load_csv("models/feature_importance_q1.csv")
    if imp is not None:
        st.plotly_chart(px.bar(imp.head(12).iloc[::-1], x="importance", y="feature", orientation="h",
                               title="Q1 permutation importance (association, not causation)"))


def page_rules():
    st.header("Association rules")
    r = load_csv("rules/top_rules.csv")
    if r is None:
        st.info("Rules not generated yet (optional expert module — Yusra).")
        return
    st.dataframe(r, hide_index=True)


def page_about():
    st.header("About")
    st.markdown("""
**Diabetes Risk Miner** — DS311 Data Mining project (Yusra Khosa, Zafeer Rajput, Faizan Bukhari).
Data: CDC Diabetes Health Indicators (UCI id 891, BRFSS 2015).

**Questions:** Q1 risk factors & classification · Q2 patient clusters · Q3 complication prediction.

**Limitations:** self-reported data from one year; binary target merges diabetes and prediabetes; class imbalance;
survey bias; associations are not causal; models were not clinically validated.
""")
    st.warning(DISCLAIMER)


PAGES = {"Population overview": page_overview, "Risk estimator": page_estimator, "Patient clusters": page_clusters,
         "Model performance": page_performance, "Association rules": page_rules, "About": page_about}

st.sidebar.title("🩺 Diabetes Risk Miner")
choice = st.sidebar.radio("Go to", list(PAGES))
st.sidebar.caption(DISCLAIMER)
PAGES[choice]()
