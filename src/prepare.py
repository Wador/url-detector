import pandas as pd

df = pd.read_csv("data/raw/malicious_phish.csv")

# оставляем только два класса
df = df[df["type"].isin(["benign", "phishing"])].copy()
df["label"] = (df["type"] == "phishing").astype(int)  # 1 = подозрительный
df = df.drop_duplicates(subset="url")

# баланс классов: не больше 40000 каждого
N = 40000
parts = [g.sample(min(len(g), N), random_state=42) for _, g in df.groupby("label")]
out = pd.concat(parts).sample(frac=1, random_state=42)[["url", "label"]]

out.to_csv("data/processed/urls.csv", index=False)
print(out["label"].value_counts())
