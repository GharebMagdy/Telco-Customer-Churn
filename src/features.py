"""Feature Engineering جوه الـ Pipeline عشان نفس الحسابات تتعمل في التدريب والـ API."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SERVICE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # متوسط اللي العميل دفعه كل شهر طول عمره (لو tenure=0 نستخدم الفاتورة الحالية)
        safe_tenure = X["tenure"].replace(0, np.nan)
        X["AvgCharge"] = (X["TotalCharges"] / safe_tenure).fillna(X["MonthlyCharges"])
        # الفاتورة الحالية زادت ولا نقصت عن المتوسط؟
        X["ChargeDiff"] = X["MonthlyCharges"] - X["AvgCharge"]
        # عدد الخدمات الإضافية
        X["NumServices"] = (X[SERVICE_COLS] == "Yes").sum(axis=1)
        # من غير أمان ولا دعم فني
        X["NoProtection"] = ((X["OnlineSecurity"] != "Yes") & (X["TechSupport"] != "Yes")).astype(int)
        # دفع تلقائي
        X["AutoPay"] = X["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
        # شريحة العميل حسب المدة
        X["TenureGroup"] = pd.cut(X["tenure"], [-1, 6, 12, 24, 48, 1000],
                                  labels=["0-6", "7-12", "13-24", "25-48", "49+"]).astype(str)
        return X