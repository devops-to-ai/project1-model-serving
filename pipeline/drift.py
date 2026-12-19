from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

from pipeline.common import feature_columns, load_reference
from pipeline.schemas import DriftConfig, DriftResult


def compute_drift(
    reference: pd.DataFrame, current: pd.DataFrame, config: DriftConfig
) -> DriftResult:
    if len(current) < config.min_rows:
        raise ValueError(f'Need at least {config.min_rows} rows, got {len(current)}')

    features = feature_columns(reference)
    drifted = [
        col
        for col in features
        if ks_2samp(reference[col], current[col]).pvalue < config.p_value_threshold
    ]
    share = len(drifted) / len(features)
    return DriftResult(
        n_features=len(features),
        drifted_features=drifted,
        drift_share=round(share, 4),
        drift_detected=share >= config.drift_share_threshold,
    )


def save_evidently_report(
    reference: pd.DataFrame, current: pd.DataFrame, path: Path
) -> str:
    # Imported here so that tests and CI do not need Evidently installed
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    features = feature_columns(reference)
    definition = DataDefinition(numerical_columns=features)
    reference_ds = Dataset.from_pandas(reference[features], data_definition=definition)
    current_ds = Dataset.from_pandas(current[features], data_definition=definition)

    snapshot = Report([DataDriftPreset()]).run(current_ds, reference_ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return str(path)


if __name__ == '__main__':
    import sys

    reference = load_reference()
    current = pd.read_csv(sys.argv[1])
    print(compute_drift(reference, current, DriftConfig()).model_dump_json(indent=2))
    print(save_evidently_report(reference, current, Path('reports/drift_report.html')))
