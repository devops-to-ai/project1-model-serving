import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/raw/credit_default.csv")

# SEX is excluded from the model. A real bank would not use it for credit
# decisions. It stays in the CSV so you can run a fairness check later.
FEATURES = [c for c in df.columns if c not in ("default", "SEX")]

X = df[FEATURES]
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
print(f"ROC AUC: {roc_auc_score(y_test, proba):.3f}")
print(f"PR AUC : {average_precision_score(y_test, proba):.3f}")
print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, "model.joblib")
print("Features:", FEATURES)
print("Saved model.joblib")

