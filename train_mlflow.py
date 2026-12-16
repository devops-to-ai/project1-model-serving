import os
import mlflow
import mlflow.sklearn
SKOPS_TRUSTED = ["sklearn.tree._tree.Tree","sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("credit-card-default")

df = pd.read_csv("data/raw/credit_default.csv")
FEATURES = [c for c in df.columns if c not in ("default", "SEX")]
X, y = df[FEATURES], df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


def build_model(name, params):
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", **params),
        )
    if name == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced", n_jobs=-1, random_state=42, **params
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            class_weight="balanced", random_state=42, **params
        )
    raise ValueError(f"Unknown model: {name}")


EXPERIMENTS = [
    ("logreg", {"C": 1.0, "max_iter": 1000}),
    ("random_forest", {"n_estimators": 200, "max_depth": 8}),
    ("hist_gb", {"max_depth": 4, "learning_rate": 0.05}),
    ("random_forest", {"n_estimators": 200, "max_depth": 12}),
]

for name, params in EXPERIMENTS:
    with mlflow.start_run(run_name=name):
        model = build_model(name, params)
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        mlflow.log_param("model_name", name)
        mlflow.log_params(params)
        mlflow.set_tag("dataset", "uci-credit-card-default")

        mlflow.log_metric("roc_auc", roc_auc_score(y_test, proba))
        mlflow.log_metric("pr_auc", average_precision_score(y_test, proba))
        mlflow.log_metric("precision", precision_score(y_test, pred))
        mlflow.log_metric("recall", recall_score(y_test, pred))
        mlflow.log_metric("f1", f1_score(y_test, pred))

        mlflow.log_dict({"features": FEATURES}, "features.json")

        signature = infer_signature(X_test, proba)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            skops_trusted_types=SKOPS_TRUSTED,

        )
        print(f"{name}: roc_auc={roc_auc_score(y_test, proba):.3f}")