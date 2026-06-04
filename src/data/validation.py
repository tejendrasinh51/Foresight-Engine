import pandas as pd
from typing import Optional


class TimeSeriesValidator:
    def __init__(self, suite_name: str = "ts_suite"):
        self.suite_name = suite_name

    def validate_structure(self, df: pd.DataFrame) -> list[str]:
        errors = []
        required_cols = {"date", "target", "entity_id"}
        missing = required_cols - set(df.columns)
        if missing:
            errors.append(f"Missing required columns: {missing}")

        if "date" in df.columns:
            try:
                df["date"] = pd.to_datetime(df["date"])
            except Exception:
                errors.append("Date column cannot be parsed as datetime")

        if "target" in df.columns and df["target"].isnull().all():
            errors.append("Target column is entirely null")

        return errors

    def validate_quality(self, df: pd.DataFrame) -> dict:
        report = {
            "total_rows": len(df),
            "missing_dates": int(df["date"].isnull().sum()) if "date" in df.columns else 0,
            "missing_target": int(df["target"].isnull().sum()) if "target" in df.columns else 0,
            "negative_targets": None,
            "duplicate_dates": None,
            "outlier_count": None,
        }

        if "target" in df.columns:
            report["negative_targets"] = int((df["target"] < 0).sum())
            q1 = df["target"].quantile(0.25)
            q3 = df["target"].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            report["outlier_count"] = int(((df["target"] < lower) | (df["target"] > upper)).sum())

        if "date" in df.columns:
            report["duplicate_dates"] = int(df["date"].duplicated().sum())

        return report

    def validate(self, df: pd.DataFrame) -> bool:
        errors = self.validate_structure(df)
        if errors:
            raise ValueError(f"Validation failed: {'; '.join(errors)}")
        return True
