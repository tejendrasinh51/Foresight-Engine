import pandas as pd
import numpy as np


def create_lag_features(df: pd.DataFrame, target: str = "target", lags: list[int] | None = None) -> pd.DataFrame:
    if lags is None:
        lags = [1, 2, 3, 7, 14, 21, 28]
    df = df.copy()
    for lag in lags:
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)
    return df


def create_rolling_features(
    df: pd.DataFrame,
    target: str = "target",
    windows: list[int] | None = None,
    funcs: list[str] | None = None,
) -> pd.DataFrame:
    if windows is None:
        windows = [7, 14, 28]
    if funcs is None:
        funcs = ["mean", "std", "min", "max"]
    df = df.copy()
    for window in windows:
        for func in funcs:
            col_name = f"{target}_rolling_{window}_{func}"
            rolled = df[target].shift(1).rolling(window=window, min_periods=1)
            if func == "mean":
                df[col_name] = rolled.mean()
            elif func == "std":
                df[col_name] = rolled.std()
            elif func == "min":
                df[col_name] = rolled.min()
            elif func == "max":
                df[col_name] = rolled.max()
    return df


def create_ewm_features(df: pd.DataFrame, target: str = "target", spans: list[int] | None = None) -> pd.DataFrame:
    if spans is None:
        spans = [7, 14, 28]
    df = df.copy()
    for span in spans:
        df[f"{target}_ewm_{span}"] = df[target].shift(1).ewm(span=span).mean()
    return df


def create_diff_features(df: pd.DataFrame, target: str = "target", diffs: list[int] | None = None) -> pd.DataFrame:
    if diffs is None:
        diffs = [1, 7]
    df = df.copy()
    for d in diffs:
        df[f"{target}_diff_{d}"] = df[target].diff(d)
    return df


def create_rate_features(df: pd.DataFrame, target: str = "target", windows: list[int] | None = None) -> pd.DataFrame:
    if windows is None:
        windows = [1, 7]
    df = df.copy()
    for w in windows:
        df[f"{target}_pct_change_{w}"] = df[target].pct_change(w)
    return df
