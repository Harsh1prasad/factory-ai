
# Week 4: Flask API

from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("week4/factoryguard_model.pkl")

@app.route("/")
def home():
    return "FactoryGuard AI API is running. Use /predict endpoint."

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])
    prob = model.predict_proba(df)[0][1]

    return jsonify({
        "failure_probability": round(float(prob), 3),
        "risk": "HIGH" if prob > 0.6 else "LOW"
    })

if __name__ == "__main__":
    app.run(debug=True)
