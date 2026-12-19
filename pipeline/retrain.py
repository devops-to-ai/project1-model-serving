import os

import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline.common import TARGET, feature_columns
from pipeline.schemas import RetrainResult

MODEL_NAME = 'credit-default-model'
EXPERIMENT = 'credit-card-default-retraining'
SKOPS_TRUSTED = ['sklearn.tree._tree.Tree']
SEED = 42


def retrain_and_maybe_promote(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    min_improvement: float = 0.005,
    recent_weight: float = 5.0,
) -> RetrainResult:
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    features = feature_columns(reference)

    try:
        champion = mlflow.sklearn.load_model(f'models:/{MODEL_NAME}@champion')
    except MlflowException as exc:
        raise RuntimeError('No champion model found. Run register_best.py first.') from exc

    recent_train, recent_test = train_test_split(
        current, test_size=0.4, stratify=current[TARGET], random_state=SEED
    )
    train_df = pd.concat([reference, recent_train], ignore_index=True)
    weights = np.concatenate(
        [np.ones(len(reference)), np.full(len(recent_train), recent_weight)]
    )

    X_test, y_test = recent_test[features], recent_test[TARGET]
    champion_pr = float(
        average_precision_score(y_test, champion.predict_proba(X_test)[:, 1])
    )

    with mlflow.start_run(run_name='retrain-after-drift') as run:
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight='balanced',
            n_jobs=-1,
            random_state=SEED,
        )
        model.fit(train_df[features], train_df[TARGET], sample_weight=weights)
        proba = model.predict_proba(X_test)[:, 1]
        challenger_pr = float(average_precision_score(y_test, proba))

        mlflow.set_tag('trigger', 'drift')
        mlflow.log_params(
            {
                'rows_reference': len(reference),
                'rows_recent_train': len(recent_train),
                'recent_weight': recent_weight,
                'min_improvement': min_improvement,
            }
        )
        mlflow.log_metrics(
            {
                'recent_pr_auc': challenger_pr,
                'recent_roc_auc': float(roc_auc_score(y_test, proba)),
                'champion_recent_pr_auc': champion_pr,
            }
        )
        mlflow.sklearn.log_model(
            model,
            name='model',
            signature=infer_signature(X_test, proba),
            skops_trusted_types=SKOPS_TRUSTED,
        )
        run_id = run.info.run_id

    version = mlflow.register_model(f'runs:/{run_id}/model', MODEL_NAME)
    promoted = challenger_pr >= champion_pr + min_improvement
    client.set_model_version_tag(MODEL_NAME, version.version, 'promoted', str(promoted))
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, 'champion', version.version)

    return RetrainResult(
        new_run_id=run_id,
        challenger_pr_auc=round(challenger_pr, 4),
        champion_pr_auc=round(champion_pr, 4),
        promoted=promoted,
        new_version=str(version.version),
    )
