import pandas as pd
import numpy as np
from typing import Optional


def temporal_split(
    df: pd.DataFrame,
    val_size: float = 0.1,
    test_size: float = 0.1,
    gap: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    if n <= 1:
        raise ValueError("DataFrame must have more than 1 row")

    test_n = max(1, int(n * test_size))
    val_n = max(1, int(n * val_size))

    test_start = n - test_n
    val_start = test_start - val_n - gap

    if val_start <= 0:
        raise ValueError("One or more splits are empty. Check split ratios.")

    train = df.iloc[:val_start].copy()
    val = df.iloc[val_start + gap : test_start].copy()
    test = df.iloc[test_start:].copy()

    return train, val, test


def expanding_window_split(
    df: pd.DataFrame,
    n_splits: int = 5,
    initial_frac: float = 0.6,
    horizon: int = 14,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    n = len(df)
    initial_size = int(n * initial_frac)
    step = (n - initial_size - horizon) // n_splits

    splits = []
    for i in range(n_splits):
        train_end = initial_size + i * step
        if train_end + horizon > n:
            break
        train = df.iloc[:train_end].copy()
        test = df.iloc[train_end : train_end + horizon].copy()
        splits.append((train, test))

    return splits
