from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"
RANDOM_STATE = 42

YESNO = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
BINARY_MAP = {
    "school": "MS", "sex": "M", "address": "R", "famsize": "GT3", "Pstatus": "T",
}
NOMINAL = {
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "subject": ["mat", "por"],
}
BINARY_CHOICES = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["U", "R"],
    "famsize": ["LE3", "GT3"], "Pstatus": ["T", "A"],
    **{c: ["no", "yes"] for c in YESNO},
}
NUMERIC_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 3), "famrel": (1, 5), "freetime": (1, 5),
    "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93), "G1": (0, 20), "G2": (0, 20),
}
RAW_BASE_COLUMNS = (list(BINARY_CHOICES) + list(NOMINAL) +
                    [c for c in NUMERIC_RANGES if c not in ("G1", "G2")])
RAW_GRADE_COLUMNS = ["G1", "G2"]

AT_RISK_MAX = 9
MODERATE_MAX = 13
RISK_LABELS = ["At Risk", "Moderate", "Good"]

MERGE_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
              "Mjob", "Fjob", "reason", "nursery", "internet"]

CLUSTER_K = 4
CLUSTER_FEATURES = ["studytime", "freetime", "goout", "alc_avg", "absences_log",
                    "famrel", "health", "traveltime", "activities", "romantic", "internet"]


def risk_from_grade(g):
    g = np.asarray(g)
    return np.where(g <= AT_RISK_MAX, 0, np.where(g <= MODERATE_MAX, 1, 2))


def load_raw() -> pd.DataFrame:
    mat = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";")
    por = pd.read_csv(DATA_DIR / "student-por.csv", sep=";")
    mat["subject"], por["subject"] = "mat", "por"
    df = pd.concat([mat, por], ignore_index=True)
    df["student_id"] = df.groupby(MERGE_KEYS, sort=False).ngroup()
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["risk_id"] = risk_from_grade(d["G3"])
    d["risk"] = d["risk_id"].map(dict(enumerate(RISK_LABELS)))
    d["pass_fail"] = (d["G3"] >= 10).astype(int)
    return d


def validate_input(df: pd.DataFrame, with_grades: bool):
    need = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if with_grades else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}"]
    errors = []
    d = df[need].copy()
    for c, choices in {**BINARY_CHOICES, **NOMINAL}.items():
        d[c] = d[c].astype(str).str.strip().str.strip('"')
        bad = ~d[c].isin(choices)
        if bad.any():
            errors.append(f"'{c}': invalid value(s) in row(s) {list(d.index[bad][:5])}; allowed: {choices}")
    for c, (lo, hi) in NUMERIC_RANGES.items():
        if c not in d.columns:
            continue
        d[c] = pd.to_numeric(d[c], errors="coerce")
        bad = d[c].isna() | (d[c] < lo) | (d[c] > hi)
        if bad.any():
            errors.append(f"'{c}': value(s) missing/outside [{lo}, {hi}] in row(s) {list(d.index[bad][:5])}")
    return (d if not errors else None), errors


def engineer(df: pd.DataFrame, with_grades: bool) -> pd.DataFrame:
    d = pd.DataFrame(index=df.index)
    for c in YESNO:
        d[c] = (df[c] == "yes").astype(int)
    for c, one in BINARY_MAP.items():
        d[c] = (df[c] == one).astype(int)
    for c in ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
              "freetime", "goout", "Dalc", "Walc", "health", "absences"]:
        d[c] = df[c].astype(float)
    d["alc_avg"] = (5 * df["Dalc"] + 2 * df["Walc"]) / 7
    d["parent_edu"] = (df["Medu"] + df["Fedu"]) / 2
    d["support_count"] = d[["schoolsup", "famsup", "paid"]].sum(axis=1)
    d["social_index"] = (df["goout"] + df["freetime"]) / 2
    d["absences_log"] = np.log1p(df["absences"])
    d["high_absence"] = (df["absences"] > 10).astype(int)
    d["study_minus_fail"] = df["studytime"] - df["failures"]
    d["overage"] = (df["age"] - 17).clip(lower=0)
    for c in NOMINAL:
        d[c] = df[c].values
    if with_grades:
        d["G1"], d["G2"] = df["G1"].astype(float), df["G2"].astype(float)
        d["grade_trend"] = d["G2"] - d["G1"]
        d["grade_avg12"] = (d["G1"] + d["G2"]) / 2
    return d


def feature_lists(with_grades: bool):
    cat = list(NOMINAL)
    num = (list(BINARY_MAP) + YESNO +
           ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
            "goout", "Dalc", "Walc", "health", "absences", "alc_avg", "parent_edu",
            "support_count", "social_index", "absences_log", "high_absence",
            "study_minus_fail", "overage"])
    if with_grades:
        num += ["G1", "G2", "grade_trend", "grade_avg12"]
    return num, cat


def make_preprocessor(with_grades: bool, scale=True):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num, cat = feature_lists(with_grades)
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def split_holdout(df: pd.DataFrame, test_frac=0.2):
    from sklearn.model_selection import StratifiedGroupKFold
    n = int(round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=RANDOM_STATE)
    tr, te = next(sgkf.split(df, df["risk_id"], groups=df["student_id"]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
