import pandas as pd
import numpy as np
from typing import Type

from src.models.base import BaseForecaster
from src.evaluation.metrics import evaluate_all


def walk_forward_validation(
    df: pd.DataFrame,
    model_class: Type[BaseForecaster],
    model_kwargs: dict,
    horizon: int,
    initial_train_size: float = 0.6,
    step_size: int | None = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    n = len(df)
    initial_train = int(n * initial_train_size)
    step = step_size or (n - initial_train) // n_splits
    if step < 1:
        step = 1

    results = []
    for i in range(n_splits):
        train_end = initial_train + i * step
        test_end = min(train_end + horizon, n)

        if train_end >= n or test_end > n:
            break

        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:test_end]

        if len(test_df) < 1:
            break

        model = model_class(**model_kwargs)
        model.fit(train_df)
        preds = model.predict(len(test_df))
        lower, upper = model.predict_interval(len(test_df))

        metrics = evaluate_all(
            y_true=test_df["target"].values,
            y_pred=preds,
            y_train=train_df["target"].values,
            lower=lower,
            upper=upper,
        )
        metrics["split"] = i
        metrics["train_size"] = train_end
        metrics["test_size"] = len(test_df)
        metrics["train_end_date"] = str(train_df["date"].iloc[-1])
        results.append(metrics)

    return pd.DataFrame(results)
