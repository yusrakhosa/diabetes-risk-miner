# Yusra Khosa — Data & Evaluation Lead (+ leakage audit, association rules, report compile, slides)

Repo: https://github.com/yusrakhosa/diabetes-risk-miner     Branch to create: `yusra/main-work`

## Read this first
You go FIRST: Zafeer and Faizan import your src/data.py. Merge the base files (PR #1) before anything else, today.

## Steps
1. `git clone https://github.com/yusrakhosa/diabetes-risk-miner.git` (or `git pull` if you have it), then `cd` into it.
2. Copy everything from this zip's `repo_files/` folder into the repo (keep the folder structure; if a file already exists in the repo, keep the NEWER one and compare).
3. `pip install -r requirements.txt`
4. Run the code:
```
python -m scripts.run_eda          # figures/eda/*, outputs/data_quality_report.json
python -m scripts.make_rules       # outputs/rules/top_rules.csv
# then open notebooks A2, A3, A4 (Colab or Jupyter) and fill the Observations cells
```
5. Read `docs/team/YUSRA_TASKS.md` (your tasks + deadlines) and `docs/team/WORKFLOW.md` (git rules).
6. Push ONLY your files (list in PUSH_THESE_FILES.txt):
```
git checkout -b yusra/main-work
git add $(cat PUSH_THESE_FILES.txt)      # Windows: add them one by one, or `git add <folder>` for your own folders
git commit -m "Yusra: add code, notebooks and report section"
git push -u origin yusra/main-work       # then open a Pull Request into main on GitHub
```
7. After running: replace the [brackets] in reports/section_data_eda.md with YOUR numbers, tick the leakage checklist, and share `outputs/feature_schema.json` is already included.
Note: a few test rows can still have an identical-feature twin in train (same answers, different diabetes label). That is unavoidable with 21 mostly-binary features; exact duplicate rows are removed, which is what matters.

## Important
- The dataset is NOT in this zip (it is downloaded by `src/data.py` from UCI the first time, or put the Kaggle CSV in `data/`; see docs/DATA.md).
- I could not run your code on the real dataset (no access to it from my environment). I tested everything on synthetic data with the same columns, so the code runs, but **all result numbers must come from YOUR run**. Never write numbers in the report that you did not produce.
- Fill the Observations cells and [brackets] in your own words — you must be able to explain them in the viva (reports/viva_prep.md).
- Dependency files (not yours, do not commit): none
