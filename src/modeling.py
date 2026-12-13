import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common import RANDOM_STATE, make_preprocessor

RS = RANDOM_STATE


def classifiers():
    return {
        "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), {}, True),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RS),
            {"clf__C": [0.01, 0.05, 0.1, 0.5, 1, 5]}, True),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RS),
            {"clf__max_depth": [3, 4, 5, 8], "clf__min_samples_leaf": [3, 5, 10, 20]}, False),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RS, n_jobs=1),
            {"clf__n_estimators": [200], "clf__max_depth": [None, 8],
             "clf__min_samples_leaf": [1, 4], "clf__max_features": ["sqrt", 0.4]}, False),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RS),
            {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.03, 0.1],
             "clf__max_depth": [2, 3], "clf__subsample": [0.8]}, False),
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RS),
            {"clf__C": [0.5, 1, 5], "clf__gamma": ["scale", 0.01]}, True),
    }


def regressors():
    return {
        "Baseline (mean)": (DummyRegressor(strategy="mean"), {}, True),
        "Ridge Regression": (Ridge(random_state=RS), {"reg__alpha": [0.1, 1, 10, 30, 100]}, True),
        "Decision Tree": (DecisionTreeRegressor(random_state=RS),
                          {"reg__max_depth": [3, 4, 5, 8], "reg__min_samples_leaf": [5, 10, 20]}, False),
        "Random Forest": (RandomForestRegressor(random_state=RS, n_jobs=1),
                          {"reg__n_estimators": [200], "reg__max_depth": [None, 8],
                           "reg__min_samples_leaf": [1, 4], "reg__max_features": ["sqrt", 0.4]}, False),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=RS),
                              {"reg__n_estimators": [100, 200], "reg__learning_rate": [0.03, 0.1],
                               "reg__max_depth": [2, 3], "reg__subsample": [0.8]}, False),
    }


def build_pipeline(est, with_grades, scale, step="clf"):
    return Pipeline([("prep", make_preprocessor(with_grades, scale=scale)), (step, est)])


def cv_splitter(n=5):
    return StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=RS)


def clf_metrics(y_true, y_pred, proba=None):
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "recall_at_risk": recall_score(y_true, y_pred, labels=[0], average="macro", zero_division=0),
        "precision_at_risk": precision_score(y_true, y_pred, labels=[0], average="macro", zero_division=0),
    }
    if proba is not None and len(np.unique(y_true)) == 3 and proba.shape[1] == 3:
        out["roc_auc_ovr"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    return out


def reg_metrics(y_true, y_pred):
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}
