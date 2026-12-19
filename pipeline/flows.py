import argparse
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task

from pipeline.common import load_reference
from pipeline.drift import compute_drift, save_evidently_report
from pipeline.retrain import retrain_and_maybe_promote
from pipeline.schemas import DriftConfig, DriftResult, RetrainResult


@task
def load_reference_data() -> pd.DataFrame:
    return load_reference()


@task
def load_current_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@task
def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, config: DriftConfig
) -> DriftResult:
    result = compute_drift(reference, current, config)
    try:
        path = save_evidently_report(reference, current, Path('reports/drift_report.html'))
        result = result.model_copy(update={'report_path': path})
    except Exception as exc:
        get_run_logger().warning('Evidently report failed: %s', exc)
    return result


@task(retries=2, retry_delay_seconds=10)
def retrain(reference: pd.DataFrame, current: pd.DataFrame) -> RetrainResult:
    return retrain_and_maybe_promote(reference, current)


@flow(name='drift-check-and-retrain')
def drift_retrain_flow(
    current_path: str = 'data/current/batch.csv',
    drift_share_threshold: float = 0.3,
) -> dict:
    logger = get_run_logger()
    config = DriftConfig(drift_share_threshold=drift_share_threshold)

    reference = load_reference_data()
    current = load_current_data(current_path)

    drift = detect_drift(reference, current, config)
    logger.info(
        'Drift: %d of %d features (share %.2f) -> %s',
        len(drift.drifted_features),
        drift.n_features,
        drift.drift_share,
        drift.drifted_features,
    )
    if not drift.drift_detected:
        logger.info('No significant drift. Nothing to do.')
        return {'drift': drift.model_dump(), 'retrain': None}

    result = retrain(reference, current)
    logger.info(
        'Challenger %.4f vs champion %.4f -> promoted=%s (version %s)',
        result.challenger_pr_auc,
        result.champion_pr_auc,
        result.promoted,
        result.new_version,
    )
    return {'drift': drift.model_dump(), 'retrain': result.model_dump()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--current', default='data/current/batch.csv')
    parser.add_argument('--threshold', type=float, default=0.3)
    args = parser.parse_args()
    drift_retrain_flow(args.current, args.threshold)