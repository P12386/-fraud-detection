import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/creditcard.csv").sort_values("Time")

n = len(df)
train = df.iloc[:int(n * 0.6)]
valid = df.iloc[int(n * 0.6):int(n * 0.8)]
test = df.iloc[int(n * 0.8):]

features = [c for c in df.columns if c not in ("Time", "Class")]

for name, part in [("train", train), ("valid", valid), ("test", test)]:
    print(f"{name}: {len(part)} rows, {part['Class'].sum()} frauds")

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[features], train["Class"])

# Choose the threshold with the best F1 on the validation set
valid_scores = model.predict_proba(valid[features])[:, 1]
precision, recall, thresholds = precision_recall_curve(valid["Class"], valid_scores)
f1 = 2 * precision * recall / (precision + recall + 1e-12)
threshold = thresholds[f1[:-1].argmax()]

# Evaluate once on the test set
test_scores = model.predict_proba(test[features])[:, 1]
pred = (test_scores >= threshold).astype(int)

print(f"\nThreshold: {threshold:.4f}")
print(f"PR-AUC:    {average_precision_score(test['Class'], test_scores):.3f}")
print(f"Precision: {precision_score(test['Class'], pred):.3f}")
print(f"Recall:    {recall_score(test['Class'], pred):.3f}")
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(test["Class"], pred))
