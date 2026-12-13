import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import assistant as asst
from whatif import WHATIF_FEATURES, simulate, sweep
from common import (BINARY_CHOICES, CLUSTER_FEATURES, NOMINAL, NUMERIC_RANGES, RAW_BASE_COLUMNS,
                    RAW_GRADE_COLUMNS, RISK_LABELS, add_targets, engineer, load_raw, validate_input)

MODEL_DIR = ROOT / "models"
RES_DIR = MODEL_DIR / "results"
RISK_COLORS = {"At Risk": "#d62728", "Moderate": "#ff9f1c", "Good": "#2ca02c"}

st.set_page_config(page_title="Student Risk Analysis", page_icon="🎓", layout="wide")

LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home address", "famsize": "Family size",
    "Pstatus": "Parents' cohabitation", "Medu": "Mother's education", "Fedu": "Father's education",
    "Mjob": "Mother's job", "Fjob": "Father's job", "reason": "Reason for choosing school",
    "guardian": "Guardian", "traveltime": "Travel time to school", "studytime": "Weekly study time",
    "failures": "Past class failures", "schoolsup": "Extra school support", "famsup": "Family support",
    "paid": "Extra paid classes", "activities": "Extra-curricular activities", "nursery": "Attended nursery",
    "higher": "Wants higher education", "internet": "Internet at home", "romantic": "In a relationship",
    "famrel": "Family relationship quality", "freetime": "Free time after school", "goout": "Going out with friends",
    "Dalc": "Workday alcohol", "Walc": "Weekend alcohol", "health": "Health status", "absences": "Absences",
    "subject": "Course", "G1": "Period-1 grade (G1)", "G2": "Period-2 grade (G2)",
}
VALUE_TEXT = {
    "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}, "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"}, "famsize": {"LE3": "3 or fewer", "GT3": "More than 3"},
    "Pstatus": {"T": "Living together", "A": "Apart"}, "subject": {"mat": "Mathematics", "por": "Portuguese"},
}
SCALE_HELP = {
    "Medu": "0 none · 1 primary · 2 5th-9th grade · 3 secondary · 4 higher",
    "Fedu": "0 none · 1 primary · 2 5th-9th grade · 3 secondary · 4 higher",
    "traveltime": "1: <15 min · 2: 15-30 min · 3: 30-60 min · 4: >1 h",
    "studytime": "1: <2 h · 2: 2-5 h · 3: 5-10 h · 4: >10 h per week",
    "failures": "Number of past class failures (0-3)", "famrel": "1 very bad … 5 excellent",
    "freetime": "1 very low … 5 very high", "goout": "1 very low … 5 very high",
    "Dalc": "1 very low … 5 very high", "Walc": "1 very low … 5 very high", "health": "1 very bad … 5 very good",
}


@st.cache_resource(show_spinner="Loading models (first run may retrain, ~2 min)…")
def load_models():
    needed = ["clf_A", "clf_B", "reg_A", "reg_B", "cluster"]
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            return {n: joblib.load(MODEL_DIR / f"{n}.joblib") for n in needed}
    except Exception:
        from train import main as train_main
        train_main()
        return {n: joblib.load(MODEL_DIR / f"{n}.joblib") for n in needed}


@st.cache_data
def load_data():
    return add_targets(load_raw())


@st.cache_data
def load_json(name):
    p = MODEL_DIR / name
    return json.load(open(p)) if p.exists() else {}


@st.cache_data
def load_csv(name):
    p = RES_DIR / name
    return pd.read_csv(p) if p.exists() else None


models, data, metrics, ref = load_models(), load_data(), load_json("metrics.json"), load_json("reference.json")


def predict(raw_df: pd.DataFrame, with_grades: bool):
    sc = "B" if with_grades else "A"
    X = engineer(raw_df, with_grades)
    proba = models[f"clf_{sc}"].predict_proba(X)
    grade = np.clip(models[f"reg_{sc}"].predict(X), 0, 20)
    return proba.argmax(1), proba, grade


def explain_row(row: pd.Series, with_grades: bool, top=8):
    cols = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if with_grades else [])
    base = pd.DataFrame([row[cols]])
    p0 = predict(base, with_grades)[1][0, 0]
    contrib = {}
    for c in cols:
        alt = base.copy()
        alt[c] = float(ref[c]) if c in NUMERIC_RANGES else ref[c]
        contrib[c] = p0 - predict(alt, with_grades)[1][0, 0]
    s = pd.Series(contrib).sort_values(key=abs, ascending=False).head(top)
    return s.sort_values()


def risk_badge(label):
    return f"<span style='background:{RISK_COLORS[label]};color:white;padding:4px 14px;border-radius:14px;font-weight:700'>{label}</span>"


def disclaimer():
    st.info("⚠️ **Risk estimates are statistical indications, not definitive judgments.** They are based on "
            "patterns in two Portuguese secondary schools (2005-06) and must never be used alone to label, "
            "grade or make decisions about a student. Use them to start a supportive conversation.")


st.sidebar.title("🎓 Student Risk Analysis")
st.sidebar.caption("Data Mining (AIE323) · Project 3")
page = st.sidebar.radio("Navigate", ["🔮 Predict a student", "🔀 What-if simulator", "🤖 Data-mining assistant",
                                     "📂 Batch CSV scoring", "👥 Student groups",
                                     "📊 Data explorer", "🧪 Model performance", "ℹ️ About & limitations"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Training data: {len(data)} enrolments · {data.student_id.nunique()} students")


if page.startswith("🔮"):
    st.title("🔮 Grade & risk prediction")
    disclaimer()
    with_grades = st.toggle("I know the first two period grades (G1, G2) → more accurate mid-term model",
                            value=False)
    st.caption("Without grades the model uses only background & behaviour (early-warning, less precise). "
               "With G1/G2 it becomes much more accurate.")

    with st.form("student_form"):
        c1, c2, c3 = st.columns(3)
        vals = {}

        def widget(col, c):
            lab = LABELS[c]
            if c in BINARY_CHOICES:
                opts = BINARY_CHOICES[c]
                dv = ref.get(c)
                idx = opts.index(dv) if dv in opts else 0
                return col.selectbox(lab, opts, index=idx, format_func=lambda v: VALUE_TEXT.get(c, {}).get(v, v), key=c)
            if c in NOMINAL:
                opts = NOMINAL[c]
                dv = ref.get(c)
                return col.selectbox(lab, opts, index=opts.index(dv) if dv in opts else 0,
                                     format_func=lambda v: VALUE_TEXT.get(c, {}).get(v, v.replace("_", " ").title()), key=c)
            lo, hi = NUMERIC_RANGES[c]
            default = int(min(max(round(ref.get(c, lo)), lo), hi))
            return col.number_input(lab, min_value=int(lo), max_value=int(hi), value=default, step=1,
                                    help=SCALE_HELP.get(c), key=c)

        groups = {
            c1: ["subject", "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob"],
            c2: ["reason", "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
                 "activities", "nursery", "higher"],
            c3: ["internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"],
        }
        for col, cs in groups.items():
            for c in cs:
                vals[c] = widget(col, c)
        if with_grades:
            g1, g2 = st.columns(2)
            vals["G1"] = g1.number_input(LABELS["G1"], 0, 20, 10, 1)
            vals["G2"] = g2.number_input(LABELS["G2"], 0, 20, 10, 1)
        go_btn = st.form_submit_button("Predict", type="primary")

    if go_btn:
        raw = pd.DataFrame([vals])
        clean, errs = validate_input(raw, with_grades)
        if errs:
            st.error("Please fix the input:\n\n" + "\n".join(f"- {e}" for e in errs))
        else:
            try:
                rid, proba, grade = predict(clean, with_grades)
                label = RISK_LABELS[int(rid[0])]
                st.markdown("### Result")
                m1, m2, m3 = st.columns([1.2, 1, 1])
                m1.markdown(f"**Predicted risk category**<br>{risk_badge(label)}", unsafe_allow_html=True)
                m2.metric("Predicted final grade (G3)", f"{grade[0]:.1f} / 20")
                m3.metric("Probability of At Risk", f"{proba[0, 0]:.0%}")
                fig = go.Figure(go.Bar(x=RISK_LABELS, y=proba[0], marker_color=[RISK_COLORS[l] for l in RISK_LABELS],
                                       text=[f"{p:.0%}" for p in proba[0]], textposition="auto"))
                fig.update_layout(title="Class probabilities", yaxis=dict(range=[0, 1], tickformat=".0%"), height=320)
                st.plotly_chart(fig, width="stretch")

                st.markdown("#### Why? (what pushes this student's risk up or down)")
                contrib = explain_row(clean.iloc[0], with_grades)
                lbl = [f"{LABELS[c]} = {VALUE_TEXT.get(c, {}).get(clean.iloc[0][c], clean.iloc[0][c])}" for c in contrib.index]
                fig2 = go.Figure(go.Bar(x=contrib.values, y=lbl, orientation="h",
                                        marker_color=["#d62728" if v > 0 else "#2ca02c" for v in contrib.values]))
                fig2.update_layout(height=380, xaxis_title="Change in P(At Risk) vs. a typical student value",
                                   margin=dict(l=10))
                st.plotly_chart(fig2, width="stretch")
                st.caption("Method: each input is replaced, one at a time, by the typical value in the training data; "
                           "the bar shows how much the At-Risk probability changes. Red = increases risk, green = reduces it. "
                           "This describes the model's behaviour, not causes.")

                cl = models["cluster"]
                Xc = engineer(clean, False)[CLUSTER_FEATURES]
                gid = int(cl["kmeans"].predict(cl["scaler"].transform(Xc))[0])
                st.markdown(f"#### Behaviour group: **Group {gid}**")
                st.caption("See the *Student groups* page for what this group looks like.")

                tips = []
                if clean.iloc[0]["failures"] > 0:
                    tips.append("Past failures are the strongest background warning sign → consider targeted catch-up support.")
                if clean.iloc[0]["absences"] > 10:
                    tips.append("High absences → check attendance barriers (health, transport, motivation).")
                if clean.iloc[0]["studytime"] <= 1:
                    tips.append("Very low weekly study time → help build a study routine.")
                if clean.iloc[0]["higher"] == "no":
                    tips.append("No plan for higher education → career guidance may raise motivation.")
                if tips:
                    st.markdown("**Possible supportive actions**\n" + "\n".join(f"- {t}" for t in tips))
            except Exception as e:
                st.error(f"Prediction failed: {e}")
        disclaimer()


elif page.startswith("🔀"):
    st.title("🔀 What-if simulator")
    disclaimer()
    st.markdown("Change a student's inputs and watch the **real trained models** re-predict. "
                "⚠️ The model shows *associations learned from data*, **not causal effects** - changing a habit does not guarantee the predicted change.")
    with_grades = st.toggle("Use mid-term model (G1 and G2 known)", value=False, key="wi_wg")
    src = st.radio("Baseline student", ["Typical student (dataset median/mode)", "A real record from the dataset"], horizontal=True)
    if src.startswith("A real"):
        idx = st.number_input("Dataset row (0-%d)" % (len(data) - 1), 0, len(data) - 1, 0, key="wi_idx")
        base = {c: data.iloc[int(idx)][c] for c in RAW_BASE_COLUMNS + RAW_GRADE_COLUMNS}
    else:
        base = {c: (float(ref[c]) if c in NUMERIC_RANGES else ref[c]) for c in RAW_BASE_COLUMNS + RAW_GRADE_COLUMNS}
    for c in NUMERIC_RANGES:
        base[c] = float(base[c])
    feats = [f for f in WHATIF_FEATURES if with_grades or f not in ("G1", "G2")]

    PRESETS = {"(none - manual)": {}, "Study more (study time 3)": {"studytime": 3.0}, "No past failures": {"failures": 0.0},
               "Less social life (go out 2, weekend alcohol 1)": {"goout": 2.0, "Walc": 1.0},
               "Wants higher education = no": {"higher": "no"}, "Fewer absences (0)": {"absences": 0.0},
               "Mid-term grade improves (G2 +3)": {"G2": min(20.0, base["G2"] + 3)}}
    preset = st.selectbox("Quick scenario (optional)", list(PRESETS))
    changes = {}
    cols = st.columns(4)
    for i, c in enumerate(feats):
        col = cols[i % 4]
        key = f"wi_{c}_{src[:3]}_{st.session_state.get('wi_idx', 0)}_{preset}"
        start = PRESETS[preset].get(c, base[c])
        if c in BINARY_CHOICES or c in NOMINAL:
            opts = BINARY_CHOICES.get(c) or NOMINAL[c]
            v = col.selectbox(f"{LABELS[c]}  (was: {VALUE_TEXT.get(c, {}).get(base[c], base[c])})", opts, index=opts.index(start),
                              format_func=lambda x, c=c: VALUE_TEXT.get(c, {}).get(x, x), key=key)
        else:
            lo, hi = NUMERIC_RANGES[c]
            v = col.slider(f"{LABELS[c]}  (was: {base[c]:.0f})", int(lo), int(hi), int(round(start)), key=key, help=SCALE_HELP.get(c))
            v = float(v)
        if v != base[c]:
            changes[c] = v
    st.caption("Changed inputs: " + (", ".join(f"**{LABELS[k]}**: {VALUE_TEXT.get(k, {}).get(base[k], base[k])} → {VALUE_TEXT.get(k, {}).get(v, v)}" for k, v in changes.items()) or "none"))
    try:
        res = simulate(models, base, changes, with_grades)
    except ValueError as e:
        st.error(f"Invalid input: {e}")
        res = None
    if res:
        o, m = res["original"], res["modified"]
        c1, c2, c3 = st.columns(3)
        c1.metric("P(At Risk)", f"{m['proba'][0]:.0%}", f"{res['delta_p_at_risk']*100:+.1f} pts", delta_color="inverse")
        c2.metric("Predicted G3", f"{m['grade']:.1f}", f"{res['delta_grade']:+.2f}")
        c3.metric("Predicted class", m["class"], f"was {o['class']}", delta_color="off")
        fig = go.Figure()
        fig.add_bar(name="Original", x=RISK_LABELS, y=o["proba"], marker_color="#9aa5b1", text=[f"{p:.0%}" for p in o["proba"]], textposition="auto")
        fig.add_bar(name="Modified", x=RISK_LABELS, y=m["proba"], marker_color="#1f4e79", text=[f"{p:.0%}" for p in m["proba"]], textposition="auto")
        fig.update_layout(barmode="group", title="Class probabilities: original vs modified", yaxis=dict(range=[0, 1], tickformat=".0%"), height=360)
        st.plotly_chart(fig, width="stretch")
        st.subheader("Sensitivity: sweep one input, everything else fixed")
        sf = st.selectbox("Input to sweep", feats, format_func=lambda c: LABELS[c], key="wi_sweep")
        try:
            mod_base = {**base, **changes}
            s0, s1 = sweep(models, base, sf, with_grades), sweep(models, mod_base, sf, with_grades)
            fig = go.Figure()
            fig.add_scatter(x=s0[sf].astype(str), y=s0["P(At Risk)"], mode="lines+markers", name="Original student", line=dict(color="#9aa5b1"))
            fig.add_scatter(x=s1[sf].astype(str), y=s1["P(At Risk)"], mode="lines+markers", name="Modified student", line=dict(color="#1f4e79"))
            fig.update_layout(height=340, yaxis=dict(title="P(At Risk)", tickformat=".0%", range=[0, 1]), xaxis_title=LABELS[sf])
            st.plotly_chart(fig, width="stretch")
        except ValueError as e:
            st.error(str(e))
        st.info("Reading the result: a shift here means *the model's estimate changes when this input changes*. "
                "Other unmeasured factors (motivation, teaching quality, health events) are not in the model, so this is not proof that the change would help a real student.")

elif page.startswith("🤖"):
    st.title("🤖 Data-mining assistant")
    st.caption("Ask about the dataset, mined patterns, model results or predictions. Every answer is **computed live from the project's data and trained models** - "
               "if something is not supported, the assistant says so instead of guessing.")
    try:
        key = st.secrets["ANTHROPIC_API_KEY"] or None
    except Exception:
        key = None
    use_llm = st.toggle("Friendlier wording with Claude (uses only the computed evidence)", value=False, disabled=not key,
                        help="Requires ANTHROPIC_API_KEY in Streamlit secrets. The computed evidence is always shown.")
    ctx = {"data": data, "metrics": metrics, "models": models, "ref": ref, "names": load_json("cluster_names.json")}
    examples = ["How many students are in the dataset and what share is at risk?", "How do past failures affect risk?",
                "Math vs Portuguese", "What is the average grade of girls in Mathematics?", "What are the most important factors?",
                "Which model is best and how accurate is it?", "Tell me about the behaviour groups",
                "Predict a student with failures=2, studytime=1, higher=no"]
    if "chat" not in st.session_state:
        st.session_state.chat = []
    cols = st.columns(2)
    clicked = None
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, key=f"ex{i}", width="stretch"):
            clicked = ex
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            if m.get("table") is not None:
                st.dataframe(m["table"], width="stretch")
    q = st.chat_input("Ask a question about the project…") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "text": q})
        r = asst.answer(q, ctx)
        text = r["text"]
        if use_llm and r["intent"] != "unsupported":
            evidence = r["text"] + ("\n" + r["table"].to_string() if r["table"] is not None else "") + "\nFACTS: " + json.dumps(r["facts"], default=str)[:2500]
            nice = asst.llm_rephrase(q, evidence, key)
            if nice:
                text = nice + "\n\n---\n*Computed evidence:*\n\n" + r["text"]
        st.session_state.chat.append({"role": "assistant", "text": text + f"\n\n<sub>tool: {r['intent']}</sub>", "table": r["table"]})
        st.rerun()
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


elif page.startswith("📂"):
    st.title("📂 Batch CSV scoring")
    disclaimer()
    with_grades = st.toggle("My file contains G1 and G2 columns (use mid-term model)", value=False)
    need = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if with_grades else [])
    st.markdown("**Required columns:** " + ", ".join(f"`{c}`" for c in need))
    sample = data.sample(8, random_state=1)[need]
    st.download_button("⬇️ Download a sample CSV template", sample.to_csv(index=False).encode(), "sample_students.csv", "text/csv")
    up = st.file_uploader("Upload a CSV (comma or semicolon separated)", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up, sep=None, engine="python")
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            raw = None
        if raw is not None:
            if len(raw) == 0:
                st.error("The file has no rows.")
            elif len(raw) > 5000:
                st.error("Please upload at most 5,000 rows.")
            else:
                clean, errs = validate_input(raw, with_grades)
                if errs:
                    st.error("Validation failed:\n\n" + "\n".join(f"- {e}" for e in errs))
                else:
                    rid, proba, grade = predict(clean, with_grades)
                    out = raw.copy()
                    out["predicted_risk"] = [RISK_LABELS[i] for i in rid]
                    out["p_at_risk"] = proba[:, 0].round(3)
                    out["p_moderate"] = proba[:, 1].round(3)
                    out["p_good"] = proba[:, 2].round(3)
                    out["predicted_G3"] = grade.round(1)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Students scored", len(out))
                    c2.metric("Flagged At Risk", int((rid == 0).sum()))
                    c3.metric("Mean predicted G3", f"{grade.mean():.1f}")
                    fig = px.histogram(out, x="predicted_risk", color="predicted_risk", color_discrete_map=RISK_COLORS,
                                       category_orders={"predicted_risk": RISK_LABELS}, title="Predicted risk distribution")
                    st.plotly_chart(fig, width="stretch")
                    st.dataframe(out.sort_values("p_at_risk", ascending=False), width="stretch")
                    st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode(), "scored_students.csv", "text/csv")
                    if "G3" in raw.columns:
                        from sklearn.metrics import accuracy_score
                        true = add_targets(raw.assign(G3=pd.to_numeric(raw["G3"], errors="coerce").fillna(0)))["risk_id"]
                        st.success(f"Your file includes G3 → agreement with the true risk category: {accuracy_score(true, rid):.1%}")


elif page.startswith("👥"):
    st.title("👥 Student behaviour groups (K-Means clustering)")
    cl = models["cluster"]
    Xc = engineer(data, False)[CLUSTER_FEATURES]
    Z = cl["scaler"].transform(Xc)
    data = data.copy()
    data["group"] = cl["kmeans"].predict(Z)
    pcs = cl["pca"].transform(Z)
    data["PC1"], data["PC2"] = pcs[:, 0], pcs[:, 1]
    st.caption(f"Clusters are built from behaviour only ({', '.join(CLUSTER_FEATURES)}) — grades are NOT used, "
               "so differences in outcomes below are discovered, not forced.")
    fig = px.scatter(data, x="PC1", y="PC2", color=data["group"].astype(str), symbol="risk", hover_data=["G3", "studytime", "goout", "absences"],
                     title="Students projected on the first two principal components", labels={"color": "Group"})
    st.plotly_chart(fig, width="stretch")
    prof = Xc.assign(group=data["group"], G3=data["G3"], at_risk=(data["risk_id"] == 0).astype(int))
    summary = prof.groupby("group").agg(size=("G3", "size"), mean_G3=("G3", "mean"), at_risk_rate=("at_risk", "mean"),
                                        **{c: (c, "mean") for c in CLUSTER_FEATURES}).round(2)
    st.subheader("Group profiles (mean values)")
    st.dataframe(summary.style.format({"at_risk_rate": "{:.0%}"}).background_gradient(cmap="RdYlGn_r", subset=["at_risk_rate"]),
                 width="stretch")
    z = prof.groupby("group")[CLUSTER_FEATURES].mean()
    z = (z - Xc.mean()) / Xc.std()
    fig = px.imshow(z.round(2), color_continuous_scale="RdBu_r", zmin=-1.5, zmax=1.5, text_auto=True, aspect="auto",
                    title="How each group differs from the average student (z-scores)")
    st.plotly_chart(fig, width="stretch")
    names = load_json("cluster_names.json")
    if names:
        st.subheader("Interpretation")
        for k, v in names.items():
            st.markdown(f"**Group {k} – {v['name']}**: {v['description']}")


elif page.startswith("📊"):
    st.title("📊 Data explorer")
    subj = st.multiselect("Course", ["mat", "por"], default=["mat", "por"], format_func=lambda v: VALUE_TEXT["subject"][v])
    d = data[data.subject.isin(subj)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(d))
    c2.metric("Mean G3", f"{d.G3.mean():.2f}")
    c3.metric("Pass rate (G3≥10)", f"{d.pass_fail.mean():.0%}")
    c4.metric("At-Risk share", f"{(d.risk_id == 0).mean():.0%}")
    t1, t2, t3 = st.tabs(["Distributions", "Factors vs grade", "Correlations"])
    with t1:
        fig = px.histogram(d, x="G3", color="risk", nbins=21, color_discrete_map=RISK_COLORS, title="Final grade (G3) by risk category")
        st.plotly_chart(fig, width="stretch")
        feat = st.selectbox("Feature", [c for c in RAW_BASE_COLUMNS if c != "subject"], format_func=lambda c: LABELS[c])
        if feat in NUMERIC_RANGES:
            st.plotly_chart(px.histogram(d, x=feat, color="risk", barmode="group", color_discrete_map=RISK_COLORS), width="stretch")
        else:
            tab = (d.groupby(feat)["risk"].value_counts(normalize=True).rename("share").reset_index())
            st.plotly_chart(px.bar(tab, x=feat, y="share", color="risk", color_discrete_map=RISK_COLORS, barmode="stack"), width="stretch")
    with t2:
        feat = st.selectbox("Compare grade by", ["studytime", "failures", "absences", "goout", "Walc", "Dalc", "Medu", "Fedu", "health", "famrel", "higher", "internet", "sex"],
                            format_func=lambda c: LABELS[c], key="fvg")
        st.plotly_chart(px.box(d, x=feat, y="G3", color=feat, title=f"G3 by {LABELS[feat]}"), width="stretch")
    with t3:
        num = d[["G1", "G2", "G3", "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]]
        st.plotly_chart(px.imshow(num.corr().round(2), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=True, aspect="auto", height=650),
                        width="stretch")


elif page.startswith("🧪"):
    st.title("🧪 Model performance (hold-out test set)")
    st.caption("Hold-out = 20 % of students never used for training or tuning. Same student never appears in both parts.")
    sc = st.radio("Scenario", ["A", "B"], horizontal=True,
                  format_func=lambda s: "A – no grades (early warning)" if s == "A" else "B – with G1 & G2 (mid-term)")
    cres, rres = load_csv(f"classification_{sc}.csv"), load_csv(f"regression_{sc}.csv")
    if cres is None:
        st.warning("Result tables not found - run `python src/train.py`.")
    else:
        info = metrics["scenarios"][sc]
        st.success(f"Deployed classifier: **{info['best_classifier']}** · deployed regressor: **{info['best_regressor']}**")
        st.subheader("Risk classification")
        show = cres.drop(columns=["best_params"]).round(3)
        st.dataframe(show, width="stretch")
        fig = px.bar(cres, x="model", y=["test_macro_f1", "test_recall_at_risk", "test_accuracy"], barmode="group", title="Hold-out comparison")
        st.plotly_chart(fig, width="stretch")
        cm = np.array(info["confusion_matrix"])
        st.plotly_chart(px.imshow(cm, x=RISK_LABELS, y=RISK_LABELS, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="Predicted", y="Actual"), title=f"Confusion matrix – {info['best_classifier']}"),
                        width="stretch")
        st.subheader("Grade regression")
        st.dataframe(rres.drop(columns=["best_params"]).round(3), width="stretch")
        imp = load_csv(f"perm_importance_{sc}.csv")
        if imp is not None:
            st.subheader("Most important factors (permutation importance, hold-out)")
            top = imp.head(12).iloc[::-1]
            st.plotly_chart(px.bar(top, x="importance", y="feature", orientation="h", error_x="std",
                                   labels={"importance": "Drop in macro-F1 when shuffled"}), width="stretch")
        fs = load_csv(f"feature_selection_{sc}.csv")
        if fs is not None:
            st.subheader("Feature selection / reduction comparison")
            st.dataframe(fs.round(3), width="stretch")


else:
    st.title("ℹ️ About, method & limitations")
    disclaimer()
    st.markdown("""
**Risk categories** (final grade G3, Portuguese 0-20 scale): **At Risk** ≤ 9 (failing; 10 is the official pass mark) ·
**Moderate** 10-13 (passing with a thin margin) · **Good** ≥ 14.

**Models.** Six classifiers (majority baseline, logistic regression, decision tree, random forest, gradient boosting, SVM) and four
regressors were tuned with grouped, stratified cross-validation; the best by CV score is deployed. Two scenarios are offered:
*A – no grades* and *B – with G1 & G2*.

**Data.** UCI *Student Performance* (Cortez & Silva, 2008): 395 Math + 649 Portuguese records from two Portuguese secondary schools.

**Known limitations**
- Small, old, two-school dataset (2005-06): results may not transfer to other schools, countries or years.
- 382 students appear in both courses; they were grouped so they never leak between train and test.
- Self-reported behaviour (alcohol, study time, health) is noisy; correlations are **not causal**.
- Models without grades are only moderately accurate - they should be used for early support, not decisions.
- Predictions are most reliable near typical values; extreme/rare inputs (e.g. 20+ absences) have little training data.
""")
