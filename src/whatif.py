import pandas as pd

from common import NUMERIC_RANGES, BINARY_CHOICES, NOMINAL, RAW_BASE_COLUMNS, RAW_GRADE_COLUMNS, RISK_LABELS, validate_input
from inference import predict

WHATIF_FEATURES = ["studytime", "failures", "absences", "goout", "Walc", "Dalc", "freetime", "health", "famrel",
                   "traveltime", "higher", "internet", "schoolsup", "famsup", "paid", "activities", "romantic",
                   "subject", "G1", "G2"]


def simulate(models, base: dict, changes: dict, with_grades: bool):
    cols = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if with_grades else [])
    mod = {**base, **changes}
    raw = pd.DataFrame([{c: base[c] for c in cols}, {c: mod[c] for c in cols}])
    clean, errs = validate_input(raw, with_grades)
    if errs:
        raise ValueError("; ".join(errs))
    rid, proba, grade = predict(models, clean, with_grades)
    return {"original": {"class": RISK_LABELS[rid[0]], "proba": proba[0], "grade": float(grade[0])},
            "modified": {"class": RISK_LABELS[rid[1]], "proba": proba[1], "grade": float(grade[1])},
            "delta_p_at_risk": float(proba[1, 0] - proba[0, 0]), "delta_grade": float(grade[1] - grade[0])}


def sweep(models, base: dict, feature: str, with_grades: bool):
    if feature in NUMERIC_RANGES:
        lo, hi = NUMERIC_RANGES[feature]
        values = list(range(int(lo), int(hi) + 1)) if hi - lo <= 25 else list(range(int(lo), int(hi) + 1, 3))
    else:
        values = BINARY_CHOICES.get(feature) or NOMINAL[feature]
    cols = RAW_BASE_COLUMNS + (RAW_GRADE_COLUMNS if with_grades else [])
    raw = pd.DataFrame([{**{c: base[c] for c in cols}, feature: v} for v in values])
    clean, errs = validate_input(raw, with_grades)
    if errs:
        raise ValueError("; ".join(errs))
    _, proba, grade = predict(models, clean, with_grades)
    return pd.DataFrame({feature: values, "P(At Risk)": proba[:, 0], "P(Moderate)": proba[:, 1],
                         "P(Good)": proba[:, 2], "Predicted G3": grade})
