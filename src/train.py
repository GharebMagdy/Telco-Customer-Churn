"""تشغيل:  python -m src.train   (من فولدر المشروع الرئيسي)"""
import json
import warnings
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import MODEL_DIR, load_clean_data, split_xy
from src.features import ChurnFeatures

warnings.filterwarnings("ignore")
RANDOM_STATE = 42


def build_pipeline(model, X_sample):
    """الـ X_sample بنستخدمه بس عشان نعرف أنهي أعمدة رقمية وأنهي نصية بعد الـ features."""
    engineered = ChurnFeatures().transform(X_sample.head(50))
    num_cols = engineered.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in engineered.columns if c not in num_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("features", ChurnFeatures()), ("pre", pre), ("model", model)])


def get_models():
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
        "RandomForest": RandomForestClassifier(n_estimators=500, max_depth=7, min_samples_leaf=5,
                                               class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
    except ImportError:
        print("xgboost مش متسطب - هنتخطاه (pip install xgboost)")
    return models


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1[:-1].argmax()])


def main():
    df = load_clean_data()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    results, oof = {}, {}
    print("== Cross-Validation على بيانات التدريب فقط ==")
    for name, model in get_models().items():
        pipe = build_pipeline(model, X_train)
        proba = cross_val_predict(pipe, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
        oof[name] = proba
        results[name] = {"roc_auc": roc_auc_score(y_train, proba),
                         "pr_auc": average_precision_score(y_train, proba)}
        print(f"{name:20s} ROC-AUC={results[name]['roc_auc']:.3f}  PR-AUC={results[name]['pr_auc']:.3f}")

    best = max(results, key=lambda n: results[n]["pr_auc"])
    threshold = best_f1_threshold(y_train, oof[best])
    print(f"\nأحسن موديل: {best} | threshold (من الـ CV): {threshold:.2f}")

    final = build_pipeline(get_models()[best], X_train).fit(X_train, y_train)
    proba_test = final.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= threshold).astype(int)
    test_metrics = {"roc_auc": roc_auc_score(y_test, proba_test),
                    "pr_auc": average_precision_score(y_test, proba_test)}
    print("\n== التقييم النهائي على Test (أول مرة نشوفه) ==")
    print(f"ROC-AUC={test_metrics['roc_auc']:.3f}  PR-AUC={test_metrics['pr_auc']:.3f}")
    print(classification_report(y_test, pred_test, target_names=["No", "Yes"]))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / "churn_pipeline.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(
        {"best_model": best, "threshold": threshold, "cv": results, "test": test_metrics}, indent=2))
    print("اتحفظ: model/churn_pipeline.joblib + model/metadata.json")


if __name__ == "__main__":
    main()