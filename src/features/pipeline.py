import pandas as pd
from typing import Optional

from src.features.temporal import (
    create_lag_features,
    create_rolling_features,
    create_ewm_features,
    create_diff_features,
)
from src.features.calendar import create_calendar_features
from src.features.fourier import add_fourier_series


class FeaturePipeline:
    def __init__(
        self,
        lags: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        rolling_funcs: list[str] | None = None,
        ewm_spans: list[int] | None = None,
        diffs: list[int] | None = None,
        calendar_country: str = "US",
        yearly_fourier: int = 10,
        weekly_fourier: int = 3,
        include_calendar: bool = True,
        include_fourier: bool = True,
    ):
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.rolling_funcs = rolling_funcs
        self.ewm_spans = ewm_spans
        self.diffs = diffs
        self.calendar_country = calendar_country
        self.yearly_fourier = yearly_fourier
        self.weekly_fourier = weekly_fourier
        self.include_calendar = include_calendar
        self.include_fourier = include_fourier

    def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()

        result = create_lag_features(result, "target", self.lags)
        result = create_rolling_features(result, "target", self.rolling_windows, self.rolling_funcs)
        result = create_ewm_features(result, "target", self.ewm_spans)

        if self.diffs:
            result = create_diff_features(result, "target", self.diffs)

        if self.include_calendar:
            result = create_calendar_features(result, country=self.calendar_country)

        if self.include_fourier:
            result = add_fourier_series(
                result,
                yearly_order=self.yearly_fourier,
                weekly_order=self.weekly_fourier,
            )

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
