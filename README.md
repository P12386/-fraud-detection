# Credit Card Fraud Detection

An XGBoost model that scores card transactions, served with FastAPI.

## Data
284,807 transactions, 492 of them fraud (0.17%).
Source: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
Save it as data/creditcard.csv.

## Method
Time-based split: 60% train, 20% validation, 20% test.
The alert threshold is chosen on the validation set (best F1).

## Test results (75 frauds)
| Model | PR-AUC | Precision | Recall | False alarms |
|---|---|---|---|---|
| Logistic regression | 0.696 | 0.675 | 0.720 | 26 |
| XGBoost | 0.791 | 0.944 | 0.680 | 3 |

XGBoost raises fewer false alarms but misses 3 more frauds.

## Explainability
![SHAP summary](shap_summary.png)

## Run
    pip install -r requirements.txt
    python train_xgb.py
    python -m uvicorn app:app

API docs: http://127.0.0.1:8000/docs

## Limitations
Features V1 to V28 are anonymised, and the data covers only two days.
