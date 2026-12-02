from flask import Flask, request, jsonify
import joblib
from pathlib import Path
import pandas as pd

app = Flask(__name__)

def load_model():
    model_path = Path(__file__).parent.parent / 'model' / 'random_forest_model.joblib'
    model = joblib.load(model_path)
    return model

def extract_data(data):
    df = pd.DataFrame({
        "gender": [data.get('gender')],
        "SeniorCitizen": [data.get('SeniorCitizen')],
        "Partner": [data.get('Partner')],
        "Dependents": [data.get('Dependents')],
        "tenure": [data.get('tenure')],
        "PhoneService": [data.get('PhoneService')],
        "MultipleLines": [data.get('MultipleLines')],
        "InternetService": [data.get('InternetService')],
        "OnlineSecurity": [data.get('OnlineSecurity')],
        "OnlineBackup": [data.get('OnlineBackup')],
        "DeviceProtection": [data.get('DeviceProtection')],
        "TechSupport": [data.get('TechSupport')],
        "StreamingTV": [data.get('StreamingTV')],
        "StreamingMovies": [data.get('StreamingMovies')],
        "Contract": [data.get('Contract')],
        "PaperlessBilling": [data.get('PaperlessBilling')],
        "PaymentMethod": [data.get('PaymentMethod')],
        "MonthlyCharges": [data.get('MonthlyCharges')],
        "TotalCharges": [data.get('TotalCharges')]
    })
    return df

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    df = extract_data(data)
    model = load_model()
    result = model.predict(df)
    if result[0] == 1:
        return jsonify({"prediction": "The customer is likely to churn."})  
    else:
        return jsonify({"prediction": "The customer is not likely to churn."})

if __name__ == '__main__':
    app.run(port=5002, debug=True)