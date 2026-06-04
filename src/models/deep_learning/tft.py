import numpy as np
import pandas as pd
from typing import Optional


def build_tft_dataset(
    df: pd.DataFrame,
    max_encoder_length: int = 60,
    max_prediction_length: int = 14,
):
    try:
        from pytorch_forecasting import TimeSeriesDataSet
    except ImportError:
        raise ImportError("pytorch-forecasting is required. Install with: poetry install --with deep-learning")

    if "time_idx" not in df.columns:
        df = df.copy()
        df["time_idx"] = range(len(df))

    training = TimeSeriesDataSet(
        df[
            df["date"] <= df["date"].max() - pd.Timedelta(days=max_prediction_length)
        ],
        time_idx="time_idx",
        target="target",
        group_ids=["entity_id"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        time_varying_unknown_reals=["target"],
        add_relative_time_idx=True,
        add_target_scales=True,
    )
    return training


def train_tft(
    training,
    epochs: int = 50,
    hidden_size: int = 64,
    attention_head_size: int = 4,
    dropout: float = 0.1,
    batch_size: int = 64,
):
    try:
        import pytorch_lightning as pl
        from pytorch_forecasting import TemporalFusionTransformer
        from pytorch_forecasting.metrics import QuantileLoss
    except ImportError:
        raise ImportError("pytorch-forecasting and pytorch-lightning are required")

    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.03,
        hidden_size=hidden_size,
        attention_head_size=attention_head_size,
        dropout=dropout,
        hidden_continuous_size=16,
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        reduce_on_plateau_patience=4,
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        gradient_clip_val=0.1,
        accelerator="auto",
        enable_checkpointing=True,
        callbacks=[
            pl.callbacks.EarlyStopping(monitor="val_loss", patience=10, mode="min"),
            pl.callbacks.ModelCheckpoint(monitor="val_loss", mode="min"),
        ],
    )
    trainer.fit(tft, train_dataloaders=train_dataloader)
    return tft
