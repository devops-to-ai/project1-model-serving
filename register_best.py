import os

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

MODEL_NAME = "credit-default-model"
EXPERIMENT = "credit-card-default"

experiment = mlflow.get_experiment_by_name(EXPERIMENT)
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.pr_auc DESC"],
    max_results=1,
)
best = runs.iloc[0]
print(f"Best run: {best['tags.mlflow.runName']}  pr_auc={best['metrics.pr_auc']:.3f}")

result = mlflow.register_model(f"runs:/{best['run_id']}/model", MODEL_NAME)

client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", result.version)
print(f"Registered {MODEL_NAME} version {result.version} with alias 'champion'")

# Prove that it loads from the registry
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
print("Loaded model:", type(model).__name__)

