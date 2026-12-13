import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

import assistant as A
from common import RAW_BASE_COLUMNS, RAW_GRADE_COLUMNS, add_targets, engineer, load_raw
from inference import load_models
from whatif import simulate, sweep

models = load_models()
data = add_targets(load_raw())
ref = json.load(open(ROOT / "models" / "reference.json"))
ctx = {"data": data, "metrics": json.load(open(ROOT / "models" / "metrics.json")), "models": models, "ref": ref,
       "names": json.load(open(ROOT / "models" / "cluster_names.json"))}
results, log = [], []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


QUESTIONS = [
    "How many students are in the dataset and what share is at risk?",
    "How do past failures affect the risk of failing?",
    "What is the average grade of girls in Mathematics?",
    "What are the most important factors for risk?",
    "Which model is best and how accurate is it?",
    "Predict a student with failures=2, studytime=1, higher=no",
    "Who will win the world cup?",
]
ans = {q: A.answer(q, ctx) for q in QUESTIONS}

raw_m, raw_p = pd.read_csv(ROOT / "data/student-mat.csv", sep=";"), pd.read_csv(ROOT / "data/student-por.csv", sep=";")
allg3 = pd.concat([raw_m.G3, raw_p.G3])
f = ans[QUESTIONS[0]]["facts"]
check("Q1 row count = 395 + 649", f["rows"] == len(raw_m) + len(raw_p), f"{f['rows']}")
check("Q1 At-Risk share = share of G3<=9", abs(f["at_risk_share"] - (allg3 <= 9).mean()) < 1e-9, f"{f['at_risk_share']:.4f}")

f = ans[QUESTIONS[1]]["facts"]
all_df = pd.concat([raw_m, raw_p])
for k in [0, 1, 2, 3]:
    sub = all_df[all_df.failures == k].G3
    check(f"Q2 At-Risk rate for failures={k}", abs(f["rates"][str(k)] - (sub <= 9).mean()) < 1e-9, f"{f['rates'][str(k)]:.3f}")
check("Q2 correlation failures~G3", abs(f["corr_with_G3"] - np.corrcoef(all_df.failures, all_df.G3)[0, 1]) < 1e-9, f"{f['corr_with_G3']:.3f}")

f = ans[QUESTIONS[2]]["facts"]
exp = raw_m[raw_m.sex == "F"].G3
check("Q3 n girls in math", f["n"] == len(exp), f"{f['n']}")
check("Q3 mean G3 girls in math", abs(f["mean_G3"] - exp.mean()) < 1e-9, f"{f['mean_G3']:.3f}")

f = ans[QUESTIONS[3]]["facts"]
imp = pd.read_csv(ROOT / "models/results/perm_importance_A.csv").sort_values("importance", ascending=False)
check("Q4 top-5 factors equal saved permutation importance", f["top_features"][:5] == imp.feature.head(5).tolist(), ", ".join(f["top_features"][:5]))

f = ans[QUESTIONS[4]]["facts"]
mj = ctx["metrics"]["scenarios"]
mA = [r for r in mj["A"]["classification"] if r["model"] == mj["A"]["best_classifier"]][0]
mB = [r for r in mj["B"]["classification"] if r["model"] == mj["B"]["best_classifier"]][0]
check("Q5 scenario A macro-F1 equals metrics.json", abs(f["A"]["macro_f1"] - mA["test_macro_f1"]) < 1e-3, f"{f['A']['macro_f1']:.3f}")
check("Q5 scenario B macro-F1 equals metrics.json", abs(f["B"]["macro_f1"] - mB["test_macro_f1"]) < 1e-3, f"{f['B']['macro_f1']:.3f}")

f = ans[QUESTIONS[5]]["facts"]
row = {c: (float(ref[c]) if isinstance(ref[c], (int, float)) else ref[c]) for c in RAW_BASE_COLUMNS}
row.update({"failures": 2.0, "studytime": 1.0, "higher": "no"})
direct = models["clf_A"].predict_proba(engineer(pd.DataFrame([row]), False))[0, 0]
check("Q6 P(At Risk) equals direct model call", abs(f["p_at_risk"] - direct) < 1e-9, f"{f['p_at_risk']:.3f}")

check("Q7 out-of-scope question is refused", ans[QUESTIONS[6]]["intent"] == "unsupported")

rowdf = data.drop(columns=["G3", "student_id", "risk", "risk_id", "pass_fail"])
base = {c: (float(ref[c]) if isinstance(ref[c], (int, float)) else ref[c]) for c in RAW_BASE_COLUMNS + RAW_GRADE_COLUMNS}
base.update({"subject": "mat", "failures": 1.0, "studytime": 1.0, "higher": "yes", "absences": 8.0, "goout": 4.0, "Walc": 3.0,
             "Dalc": 2.0, "G1": 8.0, "G2": 8.0})
SCENARIOS = [
    ("S1 Study 5-10 h/week instead of <2 h", {"studytime": 3.0}, False),
    ("S2 No past failures instead of 1", {"failures": 0.0}, False),
    ("S3 Less going out and weekend alcohol (goout 4->2, Walc 3->1)", {"goout": 2.0, "Walc": 1.0}, False),
    ("S4 Mid-term: G2 rises from 8 to 11", {"G2": 11.0}, True),
]
sc_rows = []
for name, ch, wg in SCENARIOS:
    r = simulate(models, base, ch, wg)
    cols = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if wg else [])
    X = engineer(pd.DataFrame([{c: base[c] for c in cols}, {c: {**base, **ch}[c] for c in cols}]), wg)
    pr = models["clf_B" if wg else "clf_A"].predict_proba(X)
    check(f"{name}: simulator == direct model call", np.allclose([r["original"]["proba"][0], r["modified"]["proba"][0]], pr[:, 0]),
          f"P(At Risk) {pr[0,0]:.2f} -> {pr[1,0]:.2f}")
    sc_rows.append({"Scenario": name, "Model": "B (G1,G2)" if wg else "A (no grades)",
                    "P(At Risk) before": r["original"]["proba"][0], "P(At Risk) after": r["modified"]["proba"][0],
                    "Class before": r["original"]["class"], "Class after": r["modified"]["class"],
                    "Pred. G3 before": r["original"]["grade"], "Pred. G3 after": r["modified"]["grade"]})
sw = sweep(models, base, "absences", False)
check("Sweep returns one row per tested value and valid probabilities", len(sw) > 5 and np.allclose(sw[["P(At Risk)", "P(Moderate)", "P(Good)"]].sum(axis=1), 1))
check("S4: raising G2 lowers P(At Risk) (mid-term model)", sc_rows[3]["P(At Risk) after"] < sc_rows[3]["P(At Risk) before"])
try:
    simulate(models, base, {"studytime": 9.0}, False); check("Invalid input rejected", False)
except ValueError:
    check("Invalid input rejected (studytime=9)", True)

passed = sum(ok for _, ok, _ in results)
print(f"\n{passed}/{len(results)} checks passed")
for n, ok, d in results:
    print(("PASS " if ok else "FAIL ") + n + (f"  [{d}]" if d else ""))

sc_df = pd.DataFrame(sc_rows)
out = ["# Bonus features - test results", "", f"**{passed}/{len(results)} automated checks passed** (`python tests/test_bonus.py`).", "",
       "## Task 1 - Assistant: questions and verification", ""]
for q in QUESTIONS:
    out += [f"**Q:** {q}", "", ans[q]["text"], ""]
out += ["## Task 2 - What-if scenarios (baseline: Math student, 1 past failure, <2 h study, G1=G2=8, wants higher education)", "",
        sc_df.round(3).to_markdown(index=False) if hasattr(sc_df, "to_markdown") else sc_df.round(3).to_string(index=False), "",
        "Predictions describe associations learned by the model; they do **not** establish that changing a behaviour would cause the grade change.", "",
        "## Checks", ""] + [f"- {'PASS' if ok else 'FAIL'} - {n}" + (f" ({d})" if d else "") for n, ok, d in results]
(ROOT / "bonus").mkdir(exist_ok=True)
(ROOT / "bonus" / "bonus_results.md").write_text("\n".join(out), encoding="utf-8")
sc_df.to_csv(ROOT / "bonus" / "whatif_scenarios.csv", index=False)
sys.exit(0 if passed == len(results) else 1)
