# Credit Card Default Prediction: an MLOps Pipeline

An end-to-end MLOps project that trains a credit card default model, serves it as a containerised API, and tracks every experiment in a self-hosted MLflow server with a model registry.

I am a senior SRE / platform engineer moving into MLOps and AI infrastructure. I built this to apply what I know from running production platforms (containers, CI/CD, observability, Kubernetes) to the machine learning lifecycle.

> **Status:** work in progress, built in public. Completed stages are ticked. Later stages are planned and linked to the roadmap below.

## Project status

| Stage | What | Status |
|---|---|---|
| 1 | Environment setup, dataset download, baseline model | Done |
| 2 | FastAPI model service, Dockerfile, docker-compose | Done |
| 3 | MLflow tracking (Postgres + MinIO), model registry with `champion` alias | Done |
| 4 | Data versioning (DVC) and CI/CD with GitHub Actions | Planned |
| 5 | Kubernetes deployment, Prometheus and Grafana monitoring | Planned |
| 6 | Drift detection (Evidently) and automated retraining | Planned |

## Architecture

```
UCI dataset --> download_data.py --> data/raw/credit_default.csv
                                              |
        train_mlflow.py (3 candidate models) --logs--> MLflow server :5000
                                                        |-- Postgres: runs, metrics, model registry
                                                        |-- MinIO (S3 API): model artifacts
        register_best.py --> credit-default-model@champion

model.joblib --> FastAPI (/predict, /health) --> Docker image --> docker compose
```

TODO: replace this with a proper diagram (draw.io or Excalidraw) and add it as `docs/architecture.png`.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Modelling | scikit-learn, pandas |
| Serving | FastAPI, Pydantic, Uvicorn |
| Containers | Docker, Docker Compose |
| Experiment tracking and registry | MLflow, PostgreSQL, MinIO |
| Dev environment | Windows with WSL2 (Ubuntu), VS Code |

## Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) from the UCI Machine Learning Repository: 30,000 credit card clients in Taiwan, with about 22% defaulting in the following month.

- Features: credit limit, age, education, marital status, six months of repayment status, bill amounts and payment amounts.
- `SEX` is **excluded from the model**, because a real credit decision should not use it. It stays in the raw data so that a fairness check can be added later.
- This is a public learning dataset from 2005, not a production credit model.

Citation: Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository.

## Project structure

```
project1-model-serving/
  app/main.py                   FastAPI service
  download_data.py              fetches and saves the dataset
  train.py                      baseline model (saves model.joblib)
  train_mlflow.py               trains 3 models and logs to MLflow
  register_best.py              registers the best run and sets the alias
  Dockerfile                    API image
  docker-compose.yml            runs the API
  Dockerfile.mlflow             MLflow server image
  docker-compose.mlflow.yml     MLflow + Postgres + MinIO
  .env.example                  required settings (copy to .env)
  requirements.txt              full environment
  requirements-api.txt          slim dependencies for the API image
```

## Quick start

Prerequisites: Windows with WSL2 (Ubuntu), Docker Desktop with WSL integration, Python 3.12.

```bash
git clone https://github.com/devops-to-ai/project1-model-serving.git
cd project1-model-serving

python3 -m venv .venv          # or: uv venv --python 3.12 --seed .venv
source .venv/bin/activate
pip install -r requirements.txt

python download_data.py        # saves data/raw/credit_default.csv
python train.py                # saves model.joblib
```

### Run the prediction API

```bash
docker compose up --build
```

Open http://localhost:8000/docs for the interactive API page, or call it directly:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample.json
```

Example response:

```json
{"default_probability": 0.2, "prediction": 0, "threshold": 0.5}
```

TODO: replace the example numbers with the real response from your own run.

### Run the experiment tracking stack

```bash
cp .env.example .env           # then edit the values
docker compose -f docker-compose.mlflow.yml up -d --build
```

- MLflow UI: http://localhost:5000
- MinIO console: http://localhost:9001

```bash
python train_mlflow.py         # trains and logs 3 models
python register_best.py        # registers the best and sets the champion alias
```

## Experiment tracking

Three candidate models are trained on the same split and logged to MLflow with their parameters, metrics, a feature list and a model signature:

| Model | ROC AUC | PR AUC | Recall (default class) |
|---|---|---|---|
| Logistic regression | TODO | TODO | TODO |
| Random forest | TODO | TODO | TODO |
| Hist gradient boosting | TODO | TODO | TODO |

TODO: fill in the real numbers from your MLflow UI and add a screenshot at `docs/mlflow-compare.png`.

**Why not accuracy?** About 78% of clients do not default, so a model that always predicts "no default" is already about 78% accurate. I choose models by PR AUC and recall on the default class instead.

## Model registry

The best run by PR AUC is registered as `credit-default-model`, and the alias `champion` points to the current best version. Serving code can request `models:/credit-default-model@champion` without knowing a version number, and promoting or rolling back a model means moving the alias. Aliases replace the older Staging and Production stages.

## Design decisions

- **Model loaded once at startup**, not on each request, to keep latency low.
- **Input validation with Pydantic**, so bad requests fail with a clear 422 before reaching the model.
- **Slim, non-root API image** with dependencies installed before code, so Docker's layer cache speeds up rebuilds. It also has a health check.
- **Same library versions for training and serving**, pinned in `requirements-api.txt`, because pickled models can break across scikit-learn versions.
- **Postgres for metadata and MinIO for artifacts**, as in a production MLflow setup. MinIO speaks the S3 API, so moving to AWS S3 is a configuration change.
- **Secrets in `.env`**, which is not committed. `.env.example` documents what is needed.
- **Data and model files are not in Git.** DVC will version them in the next stage.

## Limitations and next steps

- The dataset is small and from one country and year, so results are for learning, not for real credit decisions.
- Planned: DVC for data versioning, a GitHub Actions pipeline (test, train, build, push), a Kubernetes deployment with Prometheus and Grafana, drift detection with Evidently, and automated retraining.
- Planned: explainability (feature importances or SHAP), prediction logging for audit, and a fairness check.

## Author

Sneha Yadgire. SRE and platform engineer with 14 years of experience, building toward MLOps and AI infrastructure roles.

TODO: add your LinkedIn link here.
