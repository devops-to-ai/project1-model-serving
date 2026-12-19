import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import TARGET, load_reference


def make_batch(df: pd.DataFrame, scenario: str, rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    batch = df.sample(n=rows, random_state=seed).copy().reset_index(drop=True)

    if scenario == 'mild':
        shift = rng.choice([0, 1], size=rows, p=[0.7, 0.3])
        batch['PAY_1'] = (batch['PAY_1'] + shift).clip(upper=8)

    elif scenario == 'strong':
        total_shift = np.zeros(rows)
        for col in ['PAY_1', 'PAY_2', 'PAY_3']:
            shift = rng.choice([0, 1, 2], size=rows, p=[0.5, 0.3, 0.2])
            batch[col] = (batch[col] + shift).clip(upper=8)
            total_shift += shift
        batch['LIMIT_BAL'] = (batch['LIMIT_BAL'] * 0.7).round()
        for i in range(1, 7):
            batch[f'BILL_AMT{i}'] = (batch[f'BILL_AMT{i}'] * 1.3).round()
        # Concept change: clients who start paying later are more likely to default
        flip = (total_shift > 0) & (rng.random(rows) < 0.4)
        batch.loc[flip, TARGET] = 1

    return batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['none', 'mild', 'strong'], default='none')
    parser.add_argument('--rows', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', default='data/current/batch.csv')
    args = parser.parse_args()

    batch = make_batch(load_reference(), args.scenario, args.rows, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(args.out, index=False)
    print(f'Saved {args.out}: {len(batch)} rows, default rate {batch[TARGET].mean():.3f}')
