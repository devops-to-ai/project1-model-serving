import argparse
import os
from pathlib import Path

import joblib
import mlflow

MODEL_URI = 'models:/credit-default-model@champion'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='build/model.joblib')
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
    model = mlflow.sklearn.load_model(MODEL_URI)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out)
    print(f'Saved champion to {args.out}')
