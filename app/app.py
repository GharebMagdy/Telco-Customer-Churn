import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))          # عشان joblib يلاقي src.features وهو بيحمّل الموديل

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src.features import ChurnFeatures  # noqa: F401  (لازم يتعمله import)

app = Flask(__name__)

# بنحمّل الموديل مرة واحدة عند تشغيل السيرفر، مش مع كل request
MODEL = joblib.load(ROOT / "model" / "churn_pipeline.joblib")
THRESHOLD = json.loads((ROOT / "model" / "metadata.json").read_text())["threshold"]

REQUIRED = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    missing = [c for c in REQUIRED if c not in data]
    if missing:
        return jsonify({"error": "missing fields", "fields": missing}), 400

    df = pd.DataFrame([{c: data[c] for c in REQUIRED}])
    proba = float(MODEL.predict_proba(df)[0, 1])
    return jsonify({
        "churn_probability": round(proba, 3),
        "will_churn": proba >= THRESHOLD,
        "threshold": round(THRESHOLD, 2),
    })


if __name__ == "__main__":
    app.run(port=5002, debug=True)