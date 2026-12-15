from pathlib import Path

from ucimlrepo import fetch_ucirepo

COLUMNS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

dataset = fetch_ucirepo(id=350)
X = dataset.data.features.copy()
y = dataset.data.targets.copy()

assert X.shape == (30000, 23), f"Unexpected shape: {X.shape}"

X.columns = COLUMNS                  # rename X1..X23 by position
df = X.copy()
df["default"] = y.iloc[:, 0]         # 1 = defaults next month

out = Path("data/raw/credit_default.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)

print(f"Saved {out} with shape {df.shape}")
print(df["default"].value_counts(normalize=True).round(3))
