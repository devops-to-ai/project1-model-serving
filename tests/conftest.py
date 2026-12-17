import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

import app.main as main

FEATURES = (
    ['LIMIT_BAL', 'EDUCATION', 'MARRIAGE', 'AGE']
    + [f'PAY_{i}' for i in range(1, 7)]
    + [f'BILL_AMT{i}' for i in range(1, 7)]
    + [f'PAY_AMT{i}' for i in range(1, 7)]
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope='session')
def model_path(tmp_path_factory):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.integers(0, 100000, size=(200, len(FEATURES))), columns=FEATURES
    )
    y = rng.integers(0, 2, size=200)
    model = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)
    path = tmp_path_factory.mktemp('model') / 'model.joblib'
    joblib.dump(model, path)
    return str(path)


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setattr(main, 'MODEL_PATH', model_path)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def payload():
    return json.loads((ROOT / 'sample.json').read_text())
