import joblib
import numpy as np
import pandas as pd

from common import MODEL_DIR, engineer


def load_models():
    return {n: joblib.load(MODEL_DIR / f"{n}.joblib") for n in ["clf_A", "clf_B", "reg_A", "reg_B", "cluster"]}


def predict(models, raw_df: pd.DataFrame, with_grades: bool):
    sc = "B" if with_grades else "A"
    X = engineer(raw_df, with_grades)
    proba = models[f"clf_{sc}"].predict_proba(X)
    grade = np.clip(models[f"reg_{sc}"].predict(X), 0, 20)
    return proba.argmax(1), proba, grade
