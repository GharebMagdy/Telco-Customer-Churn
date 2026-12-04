"""تحويل احتمالات الموديل لقرار بالفلوس.   تشغيل:  python -m src.business"""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.data import MODEL_DIR, ROOT, load_clean_data, split_xy
from src.features import ChurnFeatures  # noqa: F401

OFFER_COST = 20        # تكلفة العرض لكل عميل بنستهدفه ($) - افتراض
SUCCESS_RATE = 0.30    # نسبة العملاء اللي العرض بينجح معاهم - افتراض
MONTHS_SAVED = 12      # لو العميل فضل، بنكسب فاتورة 12 شهر - افتراض


def expected_profit(y_true, proba, monthly_charges, threshold,
                    offer_cost=OFFER_COST, success_rate=SUCCESS_RATE, months_saved=MONTHS_SAVED):
    targeted = proba >= threshold                       # مين هنبعتله العرض
    true_churners = targeted & (y_true == 1)            # اللي هيسيبوا فعلاً واستهدفناهم
    saved_value = (true_churners * monthly_charges * months_saved * success_rate).sum()
    total_cost = targeted.sum() * offer_cost
    return float(saved_value - total_cost)


def main():
    X, y = split_xy(load_clean_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = joblib.load(MODEL_DIR / "churn_pipeline.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())

    # 1) نختار الـ threshold من بيانات التدريب (out-of-fold) مش من الـ test
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(pipe), X_train, y_train, cv=skf, method="predict_proba")[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)
    profits = [expected_profit(y_train.values, oof, X_train["MonthlyCharges"].values, t) for t in thresholds]
    best_thr = float(thresholds[int(np.argmax(profits))])

    # 2) نقارن الاستراتيجيات على الـ test
    proba_test = pipe.predict_proba(X_test)[:, 1]
    mc, yt = X_test["MonthlyCharges"].values, y_test.values
    strategies = {
        "مفيش حملة (baseline)": expected_profit(yt, proba_test, mc, 2.0),
        "نستهدف كل العملاء": expected_profit(yt, proba_test, mc, 0.0),
        "threshold=0.5": expected_profit(yt, proba_test, mc, 0.5),
        f"threshold أحسن F1 ({meta['threshold']:.2f})": expected_profit(yt, proba_test, mc, meta["threshold"]),
        f"threshold أحسن ربح ({best_thr:.2f})": expected_profit(yt, proba_test, mc, best_thr),
    }
    print(f"الافتراضات: عرض={OFFER_COST}$ | نجاح={SUCCESS_RATE:.0%} | قيمة الاحتفاظ={MONTHS_SAVED} شهر")
    for name, p in strategies.items():
        print(f"{name:32s} الربح المتوقع = {p:>10,.0f} $")

    # 3) رسمة
    plt.figure(figsize=(8, 4.5))
    plt.plot(thresholds, profits)
    plt.axvline(best_thr, ls="--", color="red", label=f"best = {best_thr:.2f}")
    plt.xlabel("Threshold"); plt.ylabel("Expected profit ($) - train OOF")
    plt.title("Profit vs Threshold"); plt.legend(); plt.tight_layout()
    plt.savefig(ROOT / "profit_curve.png", dpi=120)

    # نحفظ توقعات الـ train (OOF) عشان الـ dashboard يحسب منها بدون إعادة تدريب
    np.savez(MODEL_DIR / "oof.npz", proba=oof, y=y_train.values,
             monthly=X_train["MonthlyCharges"].values)

    meta["profit_threshold"] = best_thr
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()