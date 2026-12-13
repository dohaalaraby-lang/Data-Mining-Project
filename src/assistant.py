import json
import re

import numpy as np
import pandas as pd

from common import (BINARY_CHOICES, CLUSTER_FEATURES, MODEL_DIR, NOMINAL, NUMERIC_RANGES, RAW_BASE_COLUMNS,
                    RAW_GRADE_COLUMNS, RISK_LABELS, engineer, validate_input)
from inference import predict

RES_DIR = MODEL_DIR / "results"

ATTRS = [
    (r"higher education|university|college|aspiration|\bhigher\b", "higher", "wish for higher education"),
    (r"fail(ure)?s?|repeat", "failures", "past failures"),
    (r"study ?time|studying|study", "studytime", "weekly study time"),
    (r"weekend alcohol|walc", "Walc", "weekend alcohol"),
    (r"workday alcohol|dalc", "Dalc", "workday alcohol"),
    (r"alcohol|drink", "Walc", "weekend alcohol"),
    (r"go(ing)? out|goout|friends", "goout", "going out with friends"),
    (r"absen\w*|attendance", "absences", "absences"),
    (r"\bage\b|older|years old", "age", "age"),
    (r"extra (school )?support|schoolsup", "schoolsup", "extra school support"),
    (r"family support|famsup", "famsup", "family support"),
    (r"paid class\w*|tutoring|\bpaid\b", "paid", "extra paid classes"),
    (r"internet", "internet", "internet at home"),
    (r"famil\w* relation|famrel", "famrel", "family relationship quality"),
    (r"romantic|relationship|dating", "romantic", "romantic relationship"),
    (r"rural|urban|address|where .*live", "address", "home address"),
    (r"\bschool\b|gabriel|mousinho", "school", "school"),
    (r"\bsex\b|gender|girls|boys|female|male", "sex", "sex"),
    (r"mother'?s? education|\bmedu\b", "Medu", "mother's education"),
    (r"father'?s? education|\bfedu\b", "Fedu", "father's education"),
    (r"travel|commute|distance", "traveltime", "travel time"),
    (r"free ?time", "freetime", "free time"),
    (r"health", "health", "health status"),
    (r"activit", "activities", "extra-curricular activities"),
    (r"math|portuguese|subject|course", "subject", "course (subject)"),
]
VALUE_NAMES = {"subject": {"mat": "Mathematics", "por": "Portuguese"}, "address": {"U": "Urban", "R": "Rural"},
               "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}, "sex": {"F": "Female", "M": "Male"}}
SUPPORTED = ("**Things I can answer (all computed live from the project's data and trained models):**\n"
             "- dataset overview and risk distribution\n"
             "- how an attribute relates to risk/grades (e.g. *\"How do past failures affect risk?\"*, *\"Math vs Portuguese\"*)\n"
             "- average grades for a group (e.g. *\"average grade of girls in math\"*)\n"
             "- most important factors / model performance / best model\n"
             "- behaviour groups (clusters)\n"
             "- a prediction for a described student (e.g. *\"predict a student with failures=2, studytime=1, higher=no\"*)")


def _bands(df, col):
    d = df.copy()
    if col == "absences":
        d["g"] = pd.cut(d["absences"], [-1, 0, 5, 10, 20, 100], labels=["0", "1-5", "6-10", "11-20", ">20"])
    elif col == "age":
        d["g"] = d["age"].clip(upper=19).astype(int).astype(str).replace("19", "19+")
    else:
        d["g"] = d[col].astype(str).map(lambda v: VALUE_NAMES.get(col, {}).get(v, v))
    return d


def group_rates(df, col):
    d = _bands(df, col)
    t = d.groupby("g", observed=True).agg(students=("G3", "size"), at_risk_rate=("risk_id", lambda s: float((s == 0).mean())),
                                          mean_G3=("G3", "mean"))
    return t.rename_axis(col)


def _pct(x):
    return f"{x:.0%}"


def _find_attr(q):
    for pat, col, label in ATTRS:
        if re.search(pat, q):
            return col, label
    return None, None


def tool_overview(ctx):
    d = ctx["data"]
    vc = d["risk"].value_counts(normalize=True)
    facts = {"rows": len(d), "students": int(d["student_id"].nunique()), "mean_G3": float(d["G3"].mean()),
             "at_risk_share": float(vc["At Risk"]), "moderate_share": float(vc["Moderate"]), "good_share": float(vc["Good"]),
             "pass_rate": float((d["G3"] >= 10).mean())}
    t = pd.DataFrame({"share": vc.loc[RISK_LABELS], "count": d["risk"].value_counts().loc[RISK_LABELS]})
    txt = (f"The dataset has **{facts['rows']:,} course enrolments** ({facts['students']} distinct students; "
           f"{(d.subject == 'mat').sum()} Mathematics + {(d.subject == 'por').sum()} Portuguese). "
           f"Mean final grade G3 = **{facts['mean_G3']:.2f}/20**, pass rate (G3 ≥ 10) = **{_pct(facts['pass_rate'])}**. "
           f"Risk classes: At Risk (G3 ≤ 9) **{_pct(facts['at_risk_share'])}**, Moderate (10-13) **{_pct(facts['moderate_share'])}**, Good (≥ 14) **{_pct(facts['good_share'])}**.")
    return txt, t, facts


def tool_attribute(ctx, col, label):
    d = ctx["data"]
    t = group_rates(d, col)
    facts = {"attribute": col, "rates": {str(k): float(v) for k, v in t["at_risk_rate"].items()},
             "mean_G3": {str(k): float(v) for k, v in t["mean_G3"].items()}, "n": {str(k): int(v) for k, v in t["students"].items()}}
    lines = [f"**At-Risk rate by {label}** (overall {_pct((d.risk_id == 0).mean())}):"]
    if col in NUMERIC_RANGES and col not in ("G1", "G2"):
        r = float(d[col].corr(d["G3"]))
        facts["corr_with_G3"] = r
        lines.append(f"Pearson correlation of {label} with G3 = **{r:+.2f}**.")
    hi, lo = t["at_risk_rate"].idxmax(), t["at_risk_rate"].idxmin()
    lines.append(f"Highest risk: **{hi}** ({_pct(t.at_risk_rate[hi])}, n={t.students[hi]}); lowest: **{lo}** ({_pct(t.at_risk_rate[lo])}, n={t.students[lo]}). "
                 "This is an association in observational data, not proof of cause.")
    return "\n\n".join(lines), t.round(3), facts


def tool_average(ctx, q):
    d = ctx["data"]
    filt = []
    if re.search(r"math", q):
        d, _ = d[d.subject == "mat"], filt.append("Mathematics")
    elif re.search(r"portug", q):
        d, _ = d[d.subject == "por"], filt.append("Portuguese")
    if re.search(r"\b(girls?|female|women)\b", q):
        d, _ = d[d.sex == "F"], filt.append("female")
    elif re.search(r"\b(boys?|male|men)\b", q):
        d, _ = d[d.sex == "M"], filt.append("male")
    facts = {"n": int(len(d)), "mean_G3": float(d.G3.mean()), "median_G3": float(d.G3.median()), "at_risk_share": float((d.risk_id == 0).mean())}
    name = " / ".join(filt) if filt else "all students"
    return (f"For **{name}** (n = {facts['n']}): mean G3 = **{facts['mean_G3']:.2f}**, median = {facts['median_G3']:.0f}, At-Risk share = **{_pct(facts['at_risk_share'])}**.",
            None, facts)


def tool_importance(ctx, q):
    sc = "B" if re.search(r"\bg1\b|\bg2\b|with grades|mid-?term|period grade", q) else "A"
    imp = pd.read_csv(RES_DIR / f"perm_importance_{sc}.csv").head(8)
    facts = {"scenario": sc, "top_features": imp["feature"].tolist(), "importance": imp["importance"].round(4).tolist()}
    name = "mid-term model (with G1, G2)" if sc == "B" else "early-warning model (no grades)"
    top = ", ".join(f"**{f}**" for f in imp["feature"].head(5))
    txt = (f"Permutation importance on the hold-out set for the {name}: the top factors are {top}. "
           "(Importance = drop in macro-F1 when the feature is shuffled.) "
           + ("`schoolsup` is a *marker* of students already struggling (they receive support), not a cause." if sc == "A" else
              "G2 and the G1/G2 average dominate, i.e. grades are very persistent."))
    return txt, imp.round(4), facts


def tool_performance(ctx, q):
    m = ctx["metrics"]["scenarios"]
    rows, facts = [], {}
    for sc in "AB":
        c = pd.read_csv(RES_DIR / f"classification_{sc}.csv")
        best = m[sc]["best_classifier"]
        r = c[c.model == best].iloc[0]
        rg = pd.read_csv(RES_DIR / f"regression_{sc}.csv")
        rr = rg[rg.model == m[sc]["best_regressor"]].iloc[0]
        rows.append({"scenario": "A – no grades" if sc == "A" else "B – with G1/G2", "classifier": best, "macro_F1": r.test_macro_f1,
                     "accuracy": r.test_accuracy, "at_risk_recall": r.test_recall_at_risk, "regressor": m[sc]["best_regressor"],
                     "RMSE": rr.test_RMSE, "R2": rr.test_R2})
        facts[sc] = {"classifier": best, "macro_f1": float(r.test_macro_f1), "accuracy": float(r.test_accuracy),
                     "recall_at_risk": float(r.test_recall_at_risk), "rmse": float(rr.test_RMSE), "r2": float(rr.test_R2)}
    t = pd.DataFrame(rows).round(3)
    a, b = facts["A"], facts["B"]
    txt = (f"Hold-out results (208 students not used for training): **Scenario A (no grades)** – {a['classifier']}, macro-F1 {a['macro_f1']:.2f}, "
           f"At-Risk recall {a['recall_at_risk']:.2f}, grade RMSE {a['rmse']:.2f}. **Scenario B (with G1, G2)** – {b['classifier']}, macro-F1 {b['macro_f1']:.2f}, "
           f"At-Risk recall {b['recall_at_risk']:.2f}, RMSE {b['rmse']:.2f}. The majority-class baseline has macro-F1 0.22. Models were selected by cross-validation, not on the hold-out.")
    return txt, t, facts


def tool_clusters(ctx):
    names = ctx["names"]
    d = ctx["data"]
    t = pd.DataFrame([{"group": k, "name": v["name"], "description": v["description"]} for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))])
    import joblib
    cl = ctx["models"]["cluster"]
    lab = cl["kmeans"].predict(cl["scaler"].transform(engineer(d, False)[CLUSTER_FEATURES]))
    rates = (d.risk_id == 0).groupby(lab).mean()
    facts = {"n_groups": len(names), "at_risk_by_group": {names[str(k)]["name"]: float(v) for k, v in rates.items()}}
    hi = max(facts["at_risk_by_group"], key=facts["at_risk_by_group"].get)
    lo = min(facts["at_risk_by_group"], key=facts["at_risk_by_group"].get)
    txt = (f"K-Means found **{len(names)} behaviour groups** (grades not used in clustering). Highest At-Risk rate: **{hi}** "
           f"({_pct(facts['at_risk_by_group'][hi])}); lowest: **{lo}** ({_pct(facts['at_risk_by_group'][lo])}). "
           "Cluster separation is weak (silhouette ≈ 0.11), so groups are tendencies, not hard types.")
    return txt, t, facts


def _parse_student(q, ref):
    vals, parsed = {}, []
    cols = {c.lower(): c for c in RAW_BASE_COLUMNS + RAW_GRADE_COLUMNS}
    for m in re.finditer(r"([a-z0-9_]+)\s*(?:=|:|is)\s*([a-z0-9_.]+)", q):
        k, v = m.group(1), m.group(2)
        if k in cols:
            col = cols[k]
            if col in NUMERIC_RANGES:
                try:
                    vals[col] = float(v)
                except ValueError:
                    continue
            else:
                choices = {**BINARY_CHOICES, **NOMINAL}[col]
                lower = {c.lower(): c for c in choices}
                alias = {"math": "mat", "mathematics": "mat", "portuguese": "por", "true": "yes", "false": "no", "1": "yes", "0": "no"}
                vv = alias.get(v, v)
                if vv in lower:
                    vals[col] = lower[vv]
                else:
                    continue
            parsed.append(col)
    for m in re.finditer(r"(\d+)\s+(past\s+)?fail", q):
        vals["failures"] = float(m.group(1)); parsed.append("failures")
    for m in re.finditer(r"(\d+)\s+absences?", q):
        vals["absences"] = float(m.group(1)); parsed.append("absences")
    if re.search(r"(no|not|without)\s+(wish|want|plan|desire)?\w*\s*(for\s+)?higher|does not want higher|doesn'?t want higher", q):
        vals["higher"] = "no"; parsed.append("higher")
    elif re.search(r"wants? higher|plans? .*higher", q):
        vals["higher"] = "yes"; parsed.append("higher")
    if re.search(r"\bmath", q):
        vals["subject"] = "mat"; parsed.append("subject")
    elif re.search(r"portug", q):
        vals["subject"] = "por"; parsed.append("subject")
    return vals, sorted(set(parsed))


def tool_predict(ctx, q):
    ref = ctx["ref"]
    vals, parsed = _parse_student(q, ref)
    if not parsed:
        return None
    with_grades = "G1" in parsed or "G2" in parsed
    cols = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if with_grades else [])
    row = {}
    for c in cols:
        row[c] = vals[c] if c in vals else (float(ref[c]) if c in NUMERIC_RANGES else ref[c])
    clean, errs = validate_input(pd.DataFrame([row]), with_grades)
    if errs:
        return ("I could not run the model: " + "; ".join(errs), None, {"error": errs})
    rid, proba, grade = predict(ctx["models"], clean, with_grades)
    facts = {"with_grades": with_grades, "given": {k: vals[k] for k in parsed}, "class": RISK_LABELS[rid[0]],
             "p_at_risk": float(proba[0, 0]), "p_moderate": float(proba[0, 1]), "p_good": float(proba[0, 2]), "predicted_G3": float(grade[0])}
    t = pd.DataFrame({"class": RISK_LABELS, "probability": proba[0].round(3)})
    mdl = "mid-term model (uses G1/G2)" if with_grades else "early-warning model (no grades)"
    txt = (f"Using the **{mdl}** with your inputs ({', '.join(f'{k}={vals[k]:g}' if isinstance(vals[k], float) else f'{k}={vals[k]}' for k in parsed)}) "
           f"and the dataset median/mode for everything else: predicted class **{facts['class']}**, P(At Risk) = **{proba[0, 0]:.0%}**, "
           f"predicted final grade ≈ **{grade[0]:.1f}/20**. This is a statistical estimate, not a judgment about a real student.")
    return txt, t, facts


def answer(question: str, ctx: dict) -> dict:
    q = question.lower().strip()
    out = None
    intent = "unsupported"
    if re.search(r"predict|chance|probability|estimate for|student with|what if", q) and not re.search(r"average|mean|median", q):
        out = tool_predict(ctx, q)
        intent = "prediction"
    if out is None and re.search(r"important|factor|driver|feature|influence|matter|predictor", q) and not re.search(r"cluster|group", q):
        out, intent = tool_importance(ctx, q), "importance"
    if out is None and re.search(r"accura|f1|recall|precision|perform|best model|which model|rmse|r2|how good|metric|baseline", q):
        out, intent = tool_performance(ctx, q), "performance"
    if out is None and re.search(r"cluster|segment|behaviou?r group|groups?\b|k-?means", q):
        out, intent = tool_clusters(ctx), "clusters"
    if out is None and re.search(r"average|mean|median", q) and re.search(r"grade|g3|score|mark", q):
        out, intent = tool_average(ctx, q), "average"
    if out is None and re.search(r"how many|overview|dataset|distribution|share|percent|proportion|at[- ]risk", q) and not _find_attr(q)[0]:
        out, intent = tool_overview(ctx), "overview"
    if out is None:
        col, label = _find_attr(q)
        if col:
            out, intent = tool_attribute(ctx, col, label), "attribute"
    if out is None and re.search(r"how many|overview|dataset|rows|students", q):
        out, intent = tool_overview(ctx), "overview"
    if out is None:
        return {"intent": "unsupported", "text": "I can't answer that from the project's data and models, and I won't guess.\n\n" + SUPPORTED,
                "table": None, "facts": {}}
    text, table, facts = out
    return {"intent": intent, "text": text, "table": table, "facts": facts}


def llm_rephrase(question: str, evidence: str, api_key: str, model="claude-sonnet-5-5", timeout=30):
    import urllib.request
    system = ("You are a data-mining assistant for a student-performance project. Answer the question using ONLY the EVIDENCE "
              "provided. Do not add numbers, causes or facts that are not in the evidence. If the evidence does not answer the "
              "question, say so. Be concise. Remind the reader that results are associations/estimates, not causal or definitive.")
    body = json.dumps({"model": model, "max_tokens": 400, "system": system,
                       "messages": [{"role": "user", "content": f"QUESTION: {question}\n\nEVIDENCE:\n{evidence}"}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
        "content-type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return "".join(b.get("text", "") for b in json.load(r)["content"])
    except Exception:
        return None
