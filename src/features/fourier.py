import numpy as np
import pandas as pd


def fourier_features(
    df: pd.DataFrame,
    period: float,
    order: int,
    date_col: str = "date",
) -> pd.DataFrame:
    df = df.copy()
    t = np.arange(len(df))
    for k in range(1, order + 1):
        df[f"fourier_sin_{int(period)}_{k}"] = np.sin(2 * np.pi * k * t / period)
        df[f"fourier_cos_{int(period)}_{k}"] = np.cos(2 * np.pi * k * t / period)
    return df


def add_fourier_series(
    df: pd.DataFrame,
    date_col: str = "date",
    yearly_order: int = 10,
    weekly_order: int = 3,
    daily_order: int = 0,
) -> pd.DataFrame:
    df = df.copy()
    if yearly_order > 0:
        df = fourier_features(df, period=365.25, order=yearly_order, date_col=date_col)
    if weekly_order > 0:
        df = fourier_features(df, period=7, order=weekly_order, date_col=date_col)
    if daily_order > 0:
        df = fourier_features(df, period=1, order=daily_order, date_col=date_col)
    return df
