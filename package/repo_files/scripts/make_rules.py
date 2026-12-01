"""Create outputs/rules/top_rules.csv (the app shows it on the 'Association rules' page). Owner: Yusra.
    python -m scripts.make_rules
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, load_clean
from src.rules import mine_rules

if __name__ == "__main__":
    r = mine_rules(load_clean())
    out = ROOT / "outputs" / "rules"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "top_rules.csv", index=False)
    print(r.to_string(index=False))
