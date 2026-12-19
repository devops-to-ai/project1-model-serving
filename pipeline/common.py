from pathlib import Path

import pandas as pd

DATA_PATH = Path('data/raw/credit_default.csv')
TARGET = 'default'
EXCLUDED = ('SEX', TARGET)


def load_reference(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED]
