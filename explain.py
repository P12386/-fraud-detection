import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from xgboost import XGBClassifier

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
test = df.iloc[int(len(df) * 0.8):]
features = [c for c in df.columns if c not in ("Time", "Class")]

model = XGBClassifier()
model.load_model("fraud_model.json")
explainer = shap.TreeExplainer(model)

# Overall: which features matter most
sample = test[features].sample(2000, random_state=42)
shap.summary_plot(explainer.shap_values(sample), sample, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)

# One transaction: why the highest-scoring one was flagged
scores = model.predict_proba(test[features])[:, 1]
row = test[features].iloc[[scores.argmax()]]
contrib = pd.Series(explainer.shap_values(row)[0], index=features)
top = contrib.abs().sort_values(ascending=False).head(5).index

print(f"Highest fraud score: {scores.max():.4f}")
print("Top reasons (positive pushes towards fraud):")
print(contrib[top].round(3))
