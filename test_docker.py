import json
import urllib.request
import pandas as pd

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
test = df.iloc[int(len(df) * 0.8):]

for label in (0, 1):
    row = test[test["Class"] == label].iloc[0].drop(["Time", "Class"])
    req = urllib.request.Request(
        "http://127.0.0.1:8001/predict",
        data=json.dumps(row.to_dict()).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as res:
        print(f"Actual class {label}:", res.read().decode())
