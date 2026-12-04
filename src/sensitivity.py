"""Sensitivity Analysis: هل الموديل بيفيد لما الافتراضات تتغير؟   تشغيل: python -m src.sensitivity"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.business import expected_profit
from src.data import MODEL_DIR, ROOT, load_clean_data, split_xy
from src.features import ChurnFeatures  # noqa: F401

COSTS = [10, 20, 50, 100, 150, 200]          # تكلفة العرض لكل عميل ($)
SUCCESS_RATES = [0.1, 0.2, 0.3, 0.5]         # نسبة نجاح العرض
THRESHOLDS = np.linspace(0.05, 0.95, 91)


def main():
    X, y = split_xy(load_clean_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = joblib.load(MODEL_DIR / "churn_pipeline.joblib")

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(pipe), X_train, y_train, cv=skf, method="predict_proba")[:, 1]
    proba_test = pipe.predict_proba(X_test)[:, 1]
    mc_tr, y_tr = X_train["MonthlyCharges"].values, y_train.values
    mc_te, y_te = X_test["MonthlyCharges"].values, y_test.values

    rows = []
    for cost in COSTS:
        for sr in SUCCESS_RATES:
            kw = dict(offer_cost=cost, success_rate=sr)
            profits = [expected_profit(y_tr, oof, mc_tr, t, **kw) for t in THRESHOLDS]
            thr = float(THRESHOLDS[int(np.argmax(profits))])        # الاختيار من الـ train
            model_p = expected_profit(y_te, proba_test, mc_te, thr, **kw)   # التقييم على الـ test
            all_p = expected_profit(y_te, proba_test, mc_te, 0.0, **kw)     # نستهدف الكل
            best_alt = max(model_p, all_p, 0.0)
            rows.append({"cost": cost, "success": sr, "best_thr": thr,
                         "model_profit": model_p, "target_all": all_p,
                         "lift_vs_all": model_p - all_p,
                         "lift_pct": (model_p - all_p) / abs(all_p) * 100 if all_p else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "sensitivity_results.csv", index=False)

    pd.set_option("display.width", 160)
    print("== الـ threshold الأحسن ==")
    print(res.pivot(index="cost", columns="success", values="best_thr").round(2))
    print("\n== مكسب الموديل مقارنة بـ 'نستهدف الكل' (بالدولار) ==")
    print(res.pivot(index="cost", columns="success", values="lift_vs_all").round(0))
    print("\n== نفس المكسب كنسبة % ==")
    print(res.pivot(index="cost", columns="success", values="lift_pct").round(1))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, col, title, fmt in [(ax[0], "best_thr", "Best threshold", "{:.2f}"),
                               (ax[1], "lift_vs_all", "Extra profit of model vs 'target everyone' ($)", "{:.0f}")]:
        pv = res.pivot(index="cost", columns="success", values=col)
        im = a.imshow(pv.values, aspect="auto", cmap="viridis")
        a.set_xticks(range(len(pv.columns))); a.set_xticklabels([f"{c:.0%}" for c in pv.columns])
        a.set_yticks(range(len(pv.index))); a.set_yticklabels([f"${c}" for c in pv.index])
        a.set_xlabel("Offer success rate"); a.set_ylabel("Offer cost"); a.set_title(title)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                a.text(j, i, fmt.format(pv.values[i, j]), ha="center", va="center", color="white", fontsize=9)
        fig.colorbar(im, ax=a)
    plt.tight_layout()
    plt.savefig(ROOT / "sensitivity_heatmap.png", dpi=120)


if __name__ == "__main__":
    main()