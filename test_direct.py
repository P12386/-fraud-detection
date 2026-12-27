print("Loading data...", flush=True)
import pandas as pd
from app import predict, Transaction

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
test = df.iloc[int(len(df) * 0.8):]

for label in (0, 1):
    row = test[test["Class"] == label].iloc[0].drop(["Time", "Class"])
    print(f"Actual class {label}:", predict(Transaction(**row.to_dict())))
