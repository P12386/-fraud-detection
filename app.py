import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import create_model

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

model = xgb.XGBClassifier()
model.load_model("fraud_model.json")
with open("threshold.txt") as f:
    THRESHOLD = float(f.read())

Transaction = create_model("Transaction", **{name: (float, ...) for name in FEATURES})
app = FastAPI(title="Fraud Detection API")

@app.post("/predict")
def predict(tx: Transaction):
    row = pd.DataFrame([tx.model_dump()])[FEATURES]
    score = float(model.predict_proba(row)[0, 1])

    contribs = model.get_booster().predict(
        xgb.DMatrix(row), pred_contribs=True,
        iteration_range=(0, model.best_iteration + 1))[0][:-1]
    top = sorted(zip(FEATURES, contribs), key=lambda x: abs(x[1]), reverse=True)[:3]

    return {
        "fraud_score": round(score, 4),
        "is_fraud": score >= THRESHOLD,
        "top_reasons": {name: round(float(value), 3) for name, value in top},
    }
