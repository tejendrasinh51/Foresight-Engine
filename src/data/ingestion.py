from pathlib import Path
from typing import Optional

import pandas as pd


class DataIngestion:
    SUPPORTED_EXTENSIONS = {".csv", ".parquet", ".json", ".xlsx"}

    def __init__(self, raw_path: str = "data/raw", processed_path: str = "data/processed"):
        self.raw_path = Path(raw_path)
        self.processed_path = Path(processed_path)
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.processed_path.mkdir(parents=True, exist_ok=True)

    def load_raw(self, filename: str) -> pd.DataFrame:
        path = self.raw_path / filename
        if not path.exists():
            raise FileNotFoundError(f"Raw data file not found: {path}")

        ext = path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(path, parse_dates=True)
        elif ext == ".parquet":
            df = pd.read_parquet(path)
        elif ext == ".json":
            df = pd.read_json(path)
        elif ext == ".xlsx":
            df = pd.read_excel(path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Use {self.SUPPORTED_EXTENSIONS}")

        return df

    def save_processed(self, df: pd.DataFrame, filename: str) -> Path:
        path = self.processed_path / filename
        ext = path.suffix.lower()
        if ext == ".csv":
            df.to_csv(path, index=False)
        elif ext == ".parquet":
            df.to_parquet(path, index=False)
        else:
            path = path.with_suffix(".parquet")
            df.to_parquet(path, index=False)
        return path

    def load_processed(self, filename: str) -> pd.DataFrame:
        path = self.processed_path / filename
        if not path.exists():
            raise FileNotFoundError(f"Processed data file not found: {path}")
        ext = path.suffix.lower()
        if ext == ".csv":
            return pd.read_csv(path, parse_dates=True)
        return pd.read_parquet(path)
