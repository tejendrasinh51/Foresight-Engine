import numpy as np
import pandas as pd
from typing import Optional


def train_nbeats(
    df: pd.DataFrame,
    horizon: int = 14,
    input_size: int = 60,
    n_blocks: list[int] | None = None,
    n_layers: int = 4,
    learning_rate: float = 1e-3,
    max_epochs: int = 100,
    batch_size: int = 32,
):
    try:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NBEATS, NHITS
    except ImportError:
        raise ImportError("neuralforecast is required. Install with: poetry install --with deep-learning")

    df = df.copy()
    if "unique_id" not in df.columns:
        df["unique_id"] = "ts_1"
    df = df.rename(columns={"date": "ds", "target": "y"})

    nf = NeuralForecast(
        models=[
            NBEATS(
                input_size=input_size,
                horizon=horizon,
                n_blocks=n_blocks or [4, 4],
                n_layers=n_layers,
                learning_rate=learning_rate,
                max_epochs=max_epochs,
                batch_size=batch_size,
            )
        ],
        freq="D",
    )

    nf.fit(df=df)
    return nf


def train_nhits(
    df: pd.DataFrame,
    horizon: int = 14,
    input_size: int = 60,
    n_blocks: list[int] | None = None,
    n_layers: int = 4,
    learning_rate: float = 1e-3,
    max_epochs: int = 100,
    batch_size: int = 32,
):
    try:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS
    except ImportError:
        raise ImportError("neuralforecast is required.")

    df = df.copy()
    if "unique_id" not in df.columns:
        df["unique_id"] = "ts_1"
    df = df.rename(columns={"date": "ds", "target": "y"})

    nf = NeuralForecast(
        models=[
            NHITS(
                input_size=input_size,
                horizon=horizon,
                n_blocks=n_blocks or [4, 4],
                n_layers=n_layers,
                learning_rate=learning_rate,
                max_epochs=max_epochs,
                batch_size=batch_size,
            )
        ],
        freq="D",
    )

    nf.fit(df=df)
    return nf
