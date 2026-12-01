# Deploying the Streamlit app (Faizan)

1. Run `python -m scripts.train_clusters` and make sure Zafeer's `outputs/models/*` are merged to `main`.
2. Commit these (they are small): `outputs/models/*.joblib`, `outputs/models/*.json|csv`, `outputs/clusters/*`, `outputs/rules/top_rules.csv`.
   Each file must be < 100 MB (GitHub hard limit); `scripts.train_models` warns if a model is > 90 MB.
3. https://share.streamlit.io → *New app* → repo `yusrakhosa/diabetes-risk-miner`, branch `main`, main file `app/streamlit_app.py`.
   (If the app already exists it redeploys automatically after each push to `main`.)
4. Python version 3.11 or 3.12 in *Advanced settings*. Dependencies come from the root `requirements.txt`.
5. Test in an incognito window and on a phone: every sidebar page, and the *Estimate* button.
6. Put the public link in README.md and in the report.

Troubleshooting: *ModuleNotFoundError: src* → keep the `sys.path.insert` lines at the top of the app. *Missing outputs/...* warning in the
app → that artifact was not committed. Slow start → models too large; reduce `n_estimators`/depth in `src/models.py`.
