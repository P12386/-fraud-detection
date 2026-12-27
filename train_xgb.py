import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score)
from xgboost import XGBClassifier

df = pd.read_csv("data/creditcard.csv").sort_values("Time")

n = len(df)
train = df.iloc[:int(n * 0.6)]
valid = df.iloc[int(n * 0.6):int(n * 0.8)]
test = df.iloc[int(n * 0.8):]
features = [c for c in df.columns if c not in ("Time", "Class")]

model = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",
    early_stopping_rounds=50,
    random_state=42,
)
model.fit(train[features], train["Class"],
          eval_set=[(valid[features], valid["Class"])], verbose=False)

# Choose the threshold on the validation set
valid_scores = model.predict_proba(valid[features])[:, 1]
precision, recall, thresholds = precision_recall_curve(valid["Class"], valid_scores)
f1 = 2 * precision * recall / (precision + recall + 1e-12)
threshold = thresholds[f1[:-1].argmax()]

test_scores = model.predict_proba(test[features])[:, 1]
pred = (test_scores >= threshold).astype(int)

print(f"Threshold: {threshold:.4f}")
print(f"PR-AUC:    {average_precision_score(test['Class'], test_scores):.3f}")
print(f"Precision: {precision_score(test['Class'], pred):.3f}")
print(f"Recall:    {recall_score(test['Class'], pred):.3f}")
print(confusion_matrix(test["Class"], pred))

model.save_model("fraud_model.json")
with open("threshold.txt", "w") as f:
    f.write(str(threshold))
