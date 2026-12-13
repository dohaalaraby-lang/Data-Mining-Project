import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (calinski_harabasz_score, confusion_matrix, davies_bouldin_score,
                             silhouette_score)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLUSTER_FEATURES, CLUSTER_K, MODEL_DIR, RANDOM_STATE, RISK_LABELS, add_targets, engineer,
                    feature_lists, load_raw, make_preprocessor, split_holdout)
from clusters import name_clusters
from modeling import (build_pipeline, classifiers, clf_metrics, cv_splitter, reg_metrics, regressors)

warnings.filterwarnings("ignore")
SCENARIOS = {"A": False, "B": True}


def _strip(params, prefix):
    return {k: v for k, v in params.items()}


def run_classification(train, test, with_grades):
    Xtr, Xte = engineer(train, with_grades), engineer(test, with_grades)
    ytr, yte, g = train["risk_id"].values, test["risk_id"].values, train["student_id"].values
    rows, fitted = [], {}
    for name, (est, grid, scale) in classifiers().items():
        pipe = build_pipeline(est, with_grades, scale, "clf")
        cv_default = cross_val_score(pipe, Xtr, ytr, groups=g, cv=cv_splitter(), scoring="f1_macro").mean()
        gs = GridSearchCV(pipe, grid or {"clf__random_state": [RANDOM_STATE]}, cv=cv_splitter(),
                          scoring="f1_macro", n_jobs=1, refit=True)
        gs.fit(Xtr, ytr, groups=g)
        pred, proba = gs.predict(Xte), gs.predict_proba(Xte)
        m = clf_metrics(yte, pred, proba)
        rows.append({"model": name, "cv_macro_f1_default": cv_default, "cv_macro_f1_tuned": gs.best_score_,
                     **{f"test_{k}": v for k, v in m.items()},
                     "best_params": json.dumps({k.split("__")[1]: v for k, v in gs.best_params_.items()}, default=str)})
        fitted[name] = gs
        print(f"  clf {name:22s} cv={gs.best_score_:.3f} test_f1={m['macro_f1']:.3f} "
              f"acc={m['accuracy']:.3f} recall_risk={m['recall_at_risk']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    best = res.loc[res[res.model != "Baseline (majority)"]["cv_macro_f1_tuned"].idxmax(), "model"]
    return res, fitted, best, (Xtr, Xte, ytr, yte)


def run_regression(train, test, with_grades):
    Xtr, Xte = engineer(train, with_grades), engineer(test, with_grades)
    ytr, yte, g = train["G3"].values, test["G3"].values, train["student_id"].values
    folds = list(cv_splitter().split(Xtr, train["risk_id"], groups=g))
    rows, fitted = [], {}
    for name, (est, grid, scale) in regressors().items():
        pipe = build_pipeline(est, with_grades, scale, "reg")
        gs = GridSearchCV(pipe, grid or {"reg__strategy": ["mean"]}, cv=folds,
                          scoring="neg_root_mean_squared_error", n_jobs=1)
        gs.fit(Xtr, ytr)
        pred = np.clip(gs.predict(Xte), 0, 20)
        m = reg_metrics(yte, pred)
        rows.append({"model": name, "cv_rmse": -gs.best_score_, **{f"test_{k}": v for k, v in m.items()},
                     "best_params": json.dumps({k.split("__")[1]: v for k, v in gs.best_params_.items()}, default=str)})
        fitted[name] = gs
        print(f"  reg {name:22s} cv_rmse={-gs.best_score_:.3f} test_rmse={m['RMSE']:.3f} r2={m['R2']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    best = res.loc[res[res.model != "Baseline (mean)"]["cv_rmse"].idxmin(), "model"]
    return res, fitted, best


def feature_selection_study(train, test, with_grades, best_params):
    Xtr, Xte = engineer(train, with_grades), engineer(test, with_grades)
    ytr, yte, g = train["risk_id"].values, test["risk_id"].values, train["student_id"].values
    rf_kw = {k: v for k, v in best_params["Random Forest"].items()}
    rf = lambda: RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1, **rf_kw)
    lr_kw = best_params["Logistic Regression"]
    lr = lambda: LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE, **lr_kw)
    prep = lambda: make_preprocessor(with_grades, scale=True)
    variants = {
        "Full feature set": lambda e: Pipeline([("prep", prep()), ("clf", e())]),
        "Filter: top-10 (mutual info)": lambda e: Pipeline([("prep", prep()), ("sel", SelectKBest(mutual_info_classif, k=10)), ("clf", e())]),
        "Filter: top-20 (mutual info)": lambda e: Pipeline([("prep", prep()), ("sel", SelectKBest(mutual_info_classif, k=20)), ("clf", e())]),
        "Embedded: L1 logistic selection": lambda e: Pipeline([("prep", prep()), ("sel", SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE))), ("clf", e())]),
        "Wrapper: RFE-15 (logistic)": lambda e: Pipeline([("prep", prep()), ("sel", RFE(LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE), n_features_to_select=15, step=3)), ("clf", e())]),
        "Reduction: PCA (95% variance)": lambda e: Pipeline([("prep", prep()), ("sel", PCA(n_components=0.95, random_state=RANDOM_STATE)), ("clf", e())]),
    }
    rows = []
    for vname, mk in variants.items():
        for ename, e in {"Logistic Regression": lr, "Random Forest": rf}.items():
            pipe = mk(e)
            cv = cross_val_score(pipe, Xtr, ytr, groups=g, cv=cv_splitter(), scoring="f1_macro").mean()
            pipe.fit(Xtr, ytr)
            m = clf_metrics(yte, pipe.predict(Xte))
            nfeat = pipe.named_steps["prep"].transform(Xtr.iloc[:2]).shape[1]
            if "sel" in pipe.named_steps:
                s = pipe.named_steps["sel"]
                nfeat = s.n_components_ if isinstance(s, PCA) else int(s.get_support().sum())
            rows.append({"variant": vname, "estimator": ename, "n_features": nfeat, "cv_macro_f1": cv,
                         "test_macro_f1": m["macro_f1"], "test_accuracy": m["accuracy"],
                         "test_recall_at_risk": m["recall_at_risk"]})
    return pd.DataFrame(rows)


def cluster_study(df):
    X = engineer(df, False)[CLUSTER_FEATURES]
    Z = StandardScaler().fit_transform(X)
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
        ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
        rows.append({"k": k, "kmeans_inertia": km.inertia_,
                     "kmeans_silhouette": silhouette_score(Z, km.labels_),
                     "kmeans_davies_bouldin": davies_bouldin_score(Z, km.labels_),
                     "kmeans_calinski": calinski_harabasz_score(Z, km.labels_),
                     "ward_silhouette": silhouette_score(Z, ag.labels_),
                     "ward_davies_bouldin": davies_bouldin_score(Z, ag.labels_)})
    return pd.DataFrame(rows)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    out_dir = MODEL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    df = add_targets(load_raw())
    train, test = split_holdout(df)
    print(f"train={len(train)} test={len(test)} students={df.student_id.nunique()}")
    metrics = {"n_train": len(train), "n_test": len(test), "scenarios": {}}
    best_params_all = {}
    for sc, wg in SCENARIOS.items():
        print(f"\n=== Scenario {sc} (with_grades={wg}) ===")
        cres, cfit, cbest, (Xtr, Xte, ytr, yte) = run_classification(train, test, wg)
        rres, rfit, rbest = run_regression(train, test, wg)
        cres.to_csv(out_dir / f"classification_{sc}.csv", index=False)
        rres.to_csv(out_dir / f"regression_{sc}.csv", index=False)
        best_params_all[sc] = {n: {k.split("__")[1]: v for k, v in g.best_params_.items()} for n, g in cfit.items()}

        gs = cfit[cbest]
        pred = gs.predict(Xte)
        cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
        pi = permutation_importance(gs.best_estimator_, Xte, yte, scoring="f1_macro", n_repeats=10,
                                    random_state=RANDOM_STATE, n_jobs=1)
        imp = pd.DataFrame({"feature": Xte.columns, "importance": pi.importances_mean,
                            "std": pi.importances_std}).sort_values("importance", ascending=False)
        imp.to_csv(out_dir / f"perm_importance_{sc}.csv", index=False)
        err = test.assign(pred=pred, true=yte)
        err.to_csv(out_dir / f"holdout_predictions_{sc}.csv", index=False)
        rg = rfit[rbest]
        rpred = np.clip(rg.predict(engineer(test, wg)), 0, 20)
        pd.DataFrame({"true": test["G3"], "pred": rpred, "subject": test["subject"]}).to_csv(
            out_dir / f"regression_predictions_{sc}.csv", index=False)

        Xall = engineer(df, wg)
        clf_final = clone(gs.best_estimator_).fit(Xall, df["risk_id"].values)
        reg_final = clone(rg.best_estimator_).fit(Xall, df["G3"].values)
        joblib.dump(clf_final, MODEL_DIR / f"clf_{sc}.joblib", compress=3)
        joblib.dump(reg_final, MODEL_DIR / f"reg_{sc}.joblib", compress=3)

        fs = feature_selection_study(train, test, wg, best_params_all[sc])
        fs.to_csv(out_dir / f"feature_selection_{sc}.csv", index=False)
        print(fs.round(3).to_string(index=False))

        metrics["scenarios"][sc] = {
            "with_grades": wg, "best_classifier": cbest, "best_regressor": rbest,
            "classification": cres.drop(columns=["best_params"]).round(4).to_dict("records"),
            "regression": rres.drop(columns=["best_params"]).round(4).to_dict("records"),
            "best_params": best_params_all[sc],
            "confusion_matrix": cm.tolist(),
            "top_features": imp.head(10)[["feature", "importance"]].round(4).to_dict("records"),
        }

    ck = cluster_study(df)
    ck.to_csv(out_dir / "cluster_selection.csv", index=False)
    print("\n", ck.round(3).to_string(index=False))
    Xc = engineer(df, False)[CLUSTER_FEATURES]
    scaler = StandardScaler().fit(Xc)
    km = KMeans(n_clusters=CLUSTER_K, n_init=50, random_state=RANDOM_STATE).fit(scaler.transform(Xc))
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(scaler.transform(Xc))
    joblib.dump({"scaler": scaler, "kmeans": km, "pca": pca, "features": CLUSTER_FEATURES},
                MODEL_DIR / "cluster.joblib", compress=3)
    lab = km.labels_
    prof = Xc.assign(group=lab).groupby("group").mean()
    summ = pd.DataFrame({"size": pd.Series(lab).value_counts().sort_index(),
                         "mean_G3": df.groupby(lab)["G3"].mean(),
                         "at_risk_rate": (df["risk_id"] == 0).groupby(lab).mean()})
    json.dump(name_clusters(prof, summ), open(MODEL_DIR / "cluster_names.json", "w"), indent=2)
    metrics["cluster"] = {"k": CLUSTER_K, "silhouette": float(silhouette_score(scaler.transform(Xc), km.labels_))}

    raw_cols = [c for c in df.columns if c not in ("student_id", "risk", "risk_id", "pass_fail", "G3")]
    ref = {}
    for c in raw_cols:
        ref[c] = (float(df[c].median()) if pd.api.types.is_numeric_dtype(df[c]) else df[c].mode().iloc[0])
    json.dump(ref, open(MODEL_DIR / "reference.json", "w"), indent=2)
    json.dump(metrics, open(MODEL_DIR / "metrics.json", "w"), indent=2, default=float)
    print("\nSaved artefacts to", MODEL_DIR)


if __name__ == "__main__":
    main()
