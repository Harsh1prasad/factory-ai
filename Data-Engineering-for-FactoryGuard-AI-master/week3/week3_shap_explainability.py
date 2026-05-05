
# Week 3: SHAP Explainability

import shap
import pandas as pd
import joblib

model = joblib.load("week4/factoryguard_model.pkl")
df = pd.read_csv("data/factoryguard_week1_clean.csv")

X = df.drop(columns=["failure_24h", "engine_id", "cycle", "RUL"])

explainer = shap.Explainer(model, X)
shap_values = explainer(X.sample(200))

shap.summary_plot(shap_values, X.sample(200))
