"""تفسير الموديل بـ SHAP.   تشغيل:  python -m src.explain"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.model_selection import train_test_split

from src.data import MODEL_DIR, ROOT, load_clean_data, split_xy
from src.features import ChurnFeatures  # noqa: F401


def get_feature_names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]


def transform_for_model(pipe, X):
    """نطبق الخطوات اللي قبل الموديل بس (features + preprocessing)."""
    Z = pipe.named_steps["pre"].transform(pipe.named_steps["features"].transform(X))
    return Z.toarray() if hasattr(Z, "toarray") else Z


def make_explainer(pipe, X_background):
    model = pipe.named_steps["model"]
    bg = transform_for_model(pipe, X_background)
    if hasattr(model, "coef_"):                       # Logistic Regression
        return shap.LinearExplainer(model, bg)
    return shap.TreeExplainer(model)                  # RF / XGBoost


def top_reasons(pipe, explainer, row_df, n=3):
    """أهم n أسباب بتزوّد احتمال الـ churn لعميل واحد."""
    Z = transform_for_model(pipe, row_df)
    vals = explainer.shap_values(Z)
    vals = vals[1] if isinstance(vals, list) else vals
    vals = np.asarray(vals)[0] if np.asarray(vals).ndim > 1 else np.asarray(vals)
    names = get_feature_names(pipe)
    order = np.argsort(vals)[::-1][:n]
    return [(names[i], float(vals[i])) for i in order if vals[i] > 0]


def main():
    X, y = split_xy(load_clean_data())
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = joblib.load(MODEL_DIR / "churn_pipeline.joblib")

    explainer = make_explainer(pipe, X_train.sample(200, random_state=42))
    Z_test = transform_for_model(pipe, X_test)
    sv = explainer.shap_values(Z_test)
    sv = sv[1] if isinstance(sv, list) else sv

    shap.summary_plot(sv, Z_test, feature_names=get_feature_names(pipe), show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(ROOT / "shap_summary.png", dpi=120, bbox_inches="tight")

    print("== أهم 3 أسباب لأول 3 عملاء خطر في الـ test ==")
    proba = pipe.predict_proba(X_test)[:, 1]
    for i in np.argsort(proba)[::-1][:3]:
        print(f"احتمال={proba[i]:.2f} ->", top_reasons(pipe, explainer, X_test.iloc[[i]]))


if __name__ == "__main__":
    main()