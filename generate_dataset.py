import numpy as np
import pandas as pd

np.random.seed(42)
n = 500

low_risk = {
    "glucose": np.random.normal(90, 8, 170),
    "blood_pressure": np.random.normal(70, 6, 170),
    "insulin": np.random.normal(80, 12, 170),
    "bmi": np.random.normal(23, 2.5, 170),
    "age": np.random.normal(28, 5, 170),
    "skin_thickness": np.random.normal(18, 4, 170),
    "pregnancies": np.random.randint(0, 3, 170).astype(float),
    "dpf": np.random.uniform(0.08, 0.3, 170),
    "label": ["Low Risk"] * 170,
}

medium_risk = {
    "glucose": np.random.normal(125, 10, 180),
    "blood_pressure": np.random.normal(82, 7, 180),
    "insulin": np.random.normal(130, 20, 180),
    "bmi": np.random.normal(30, 3, 180),
    "age": np.random.normal(42, 7, 180),
    "skin_thickness": np.random.normal(28, 5, 180),
    "pregnancies": np.random.randint(1, 5, 180).astype(float),
    "dpf": np.random.uniform(0.3, 0.7, 180),
    "label": ["Medium Risk"] * 180,
}

high_risk = {
    "glucose": np.random.normal(165, 15, 150),
    "blood_pressure": np.random.normal(95, 8, 150),
    "insulin": np.random.normal(200, 35, 150),
    "bmi": np.random.normal(37, 4, 150),
    "age": np.random.normal(55, 8, 150),
    "skin_thickness": np.random.normal(38, 6, 150),
    "pregnancies": np.random.randint(3, 10, 150).astype(float),
    "dpf": np.random.uniform(0.7, 1.5, 150),
    "label": ["High Risk"] * 150,
}

frames = []
for group in [low_risk, medium_risk, high_risk]:
    frames.append(pd.DataFrame(group))

df = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

df["glucose"] = df["glucose"].clip(50, 220).round(1)
df["blood_pressure"] = df["blood_pressure"].clip(40, 130).round(1)
df["insulin"] = df["insulin"].clip(10, 400).round(1)
df["bmi"] = df["bmi"].clip(14, 60).round(1)
df["age"] = df["age"].clip(18, 80).astype(int)
df["skin_thickness"] = df["skin_thickness"].clip(5, 60).round(1)
df["pregnancies"] = df["pregnancies"].clip(0, 12).astype(int)
df["dpf"] = df["dpf"].clip(0.05, 2.0).round(3)

df.to_csv("medical_dataset.csv", index=False)
print(f"Dataset saved: {len(df)} records")
print(df["label"].value_counts())
print(df.describe().round(2))
