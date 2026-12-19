import numpy as np
import pandas as pd
import pytest

from pipeline.drift import compute_drift
from pipeline.schemas import DriftConfig


def make_frame(seed: int, shift: int = 0, n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            'LIMIT_BAL': rng.normal(100000 + shift * 50000, 30000, n),
            'AGE': rng.integers(21, 70, n),
            'PAY_1': rng.integers(-1, 3, n) + shift,
            'default': rng.integers(0, 2, n),
        }
    )


def test_same_distribution_is_not_drift():
    result = compute_drift(
        make_frame(1), make_frame(2), DriftConfig(drift_share_threshold=0.5)
    )
    assert not result.drift_detected


def test_shifted_distribution_is_drift():
    result = compute_drift(
        make_frame(1), make_frame(2, shift=1), DriftConfig(drift_share_threshold=0.5)
    )
    assert result.drift_detected
    assert 'PAY_1' in result.drifted_features


def test_too_few_rows_raises():
    with pytest.raises(ValueError):
        compute_drift(make_frame(1), make_frame(2, n=100), DriftConfig())
