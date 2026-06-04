import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

from src.models.base import BaseForecaster


class LSTMNet(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        out = self.dropout(lstm_out[:, -1, :])
        return self.fc(out)


class LSTMForecaster(BaseForecaster):
    def __init__(
        self,
        lookback: int = 60,
        horizon: int = 14,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        patience: int = 15,
        device: str = "auto",
    ):
        self.lookback = lookback
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        self._model: LSTMNet | None = None
        self._scaler = MinMaxScaler()
        self._train_tail: np.ndarray | None = None
        self._best_loss = float("inf")

    def _create_sequences(self, data: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        X, y = [], []
        for i in range(len(data) - self.lookback - self.horizon + 1):
            X.append(data[i : i + self.lookback])
            y.append(data[i + self.lookback : i + self.lookback + self.horizon])
        return (
            torch.tensor(np.array(X), dtype=torch.float32),
            torch.tensor(np.array(y), dtype=torch.float32),
        )

    def fit(self, train: pd.DataFrame) -> "LSTMForecaster":
        series = self._scaler.fit_transform(train["target"].values.reshape(-1, 1)).flatten()

        X, y = self._create_sequences(series)
        dataset = TensorDataset(X.unsqueeze(-1), y)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model = LSTMNet(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            output_size=self.horizon,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = nn.HuberLoss()

        best_loss = float("inf")
        no_improve = 0

        for epoch in range(self.epochs):
            self._model.train()
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                output = self._model(X_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            scheduler.step(avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss
                no_improve = 0
                torch.save(self._model.state_dict(), "/tmp/lstm_best.pt")
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        self._best_loss = best_loss
        if best_loss < float("inf"):
            self._model.load_state_dict(torch.load("/tmp/lstm_best.pt"))
        self._train_tail = series[-self.lookback :]
        return self

    def predict(self, horizon: int | None = None) -> np.ndarray:
        self._model.eval()
        seq = torch.tensor(self._train_tail.reshape(1, -1, 1), dtype=torch.float32).to(self.device)
        with torch.no_grad():
            pred_scaled = self._model(seq).cpu().numpy().flatten()
        return self._scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()

    def predict_interval(
        self, horizon: int | None = None, alpha: float = 0.05, n_samples: int = 200
    ) -> tuple[np.ndarray, np.ndarray]:
        self._model.train()
        preds = []
        seq = torch.tensor(self._train_tail.reshape(1, -1, 1), dtype=torch.float32).to(self.device)
        for _ in range(n_samples):
            with torch.no_grad():
                p = self._model(seq).cpu().numpy().flatten()
            preds.append(self._scaler.inverse_transform(p.reshape(-1, 1)).flatten())
        preds = np.array(preds)
        lower = np.percentile(preds, 100 * alpha / 2, axis=0)
        upper = np.percentile(preds, 100 * (1 - alpha / 2), axis=0)
        return lower, upper

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "state_dict": self._model.state_dict(),
                "scaler": self._scaler,
                "config": {
                    "lookback": self.lookback,
                    "horizon": self.horizon,
                    "hidden_size": self.hidden_size,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                },
                "train_tail": self._train_tail,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "LSTMForecaster":
        data = joblib.load(path)
        instance = cls(**data["config"])
        instance._model = LSTMNet(
            input_size=1,
            hidden_size=data["config"]["hidden_size"],
            num_layers=data["config"]["num_layers"],
            output_size=data["config"]["horizon"],
            dropout=data["config"]["dropout"],
        )
        instance._model.load_state_dict(data["state_dict"])
        instance._scaler = data["scaler"]
        instance._train_tail = data["train_tail"]
        return instance
