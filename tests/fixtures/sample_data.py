import pandas as pd
import numpy as np


def make_series(
    n_points: int = 365,
    freq: str = "D",
    start_date: str = "2023-01-01",
    trend: float = 0.1,
    seasonality_amplitude: float = 10.0,
    noise_scale: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_points, freq=freq)
    t = np.arange(n_points)

    trend_component = trend * t
    seasonal_component = seasonality_amplitude * np.sin(2 * np.pi * t / 7)
    noise = rng.normal(0, noise_scale, n_points)

    values = 100 + trend_component + seasonal_component + noise

    return pd.DataFrame({
        "date": dates,
        "target": np.maximum(values, 0),
        "entity_id": ["test_entity"] * n_points,
    })


def make_multi_entity_series(
    n_entities: int = 3,
    n_points: int = 365,
    seed: int = 42,
) -> pd.DataFrame:
    dfs = []
    for i in range(n_entities):
        df = make_series(n_points=n_points, seed=seed + i)
        df["entity_id"] = f"entity_{i}"
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)
