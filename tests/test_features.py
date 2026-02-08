"""Tests for the feature engineering module."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.features.feature_builder import build_features_for_skill, FEATURE_COLS


def _make_skill_df(days=60, base_count=20, trend=0.05):
    """Helper: generate a synthetic skill time series."""
    dates = [datetime(2025, 12, 1) + timedelta(days=i) for i in range(days)]
    counts = [
        max(0, int(base_count * (1 + trend * i / 30) + np.random.normal(0, 2)))
        for i in range(days)
    ]
    return pd.DataFrame({"date": dates, "count": counts})


class TestFeatureBuilder:

    def test_output_columns(self):
        df = _make_skill_df(days=60)
        result = build_features_for_skill(df)
        for col in FEATURE_COLS:
            assert col in result.columns, f"Missing feature column: {col}"

    def test_lag_features_shift_correctly(self):
        df = _make_skill_df(days=60)
        result = build_features_for_skill(df)
        # lag_1d should equal the previous day's count
        valid = result.dropna(subset=["lag_1d"])
        for i in range(1, len(valid)):
            row = valid.iloc[i]
            prev = valid.iloc[i - 1]
            assert row["lag_1d"] == prev["count"]

    def test_rolling_mean_reasonable(self):
        df = _make_skill_df(days=60, base_count=30)
        result = build_features_for_skill(df)
        valid = result.dropna(subset=["rolling_mean_7d"])
        # Rolling mean should be in a reasonable range of the base count
        assert valid["rolling_mean_7d"].mean() > 10
        assert valid["rolling_mean_7d"].mean() < 60

    def test_momentum_ratio(self):
        df = _make_skill_df(days=60)
        result = build_features_for_skill(df)
        valid = result.dropna(subset=["momentum_7d_30d"])
        # Momentum should be roughly around 1.0 for stable data
        assert valid["momentum_7d_30d"].mean() > 0.5
        assert valid["momentum_7d_30d"].mean() < 2.0

    def test_weekend_flag(self):
        df = _make_skill_df(days=60)
        result = build_features_for_skill(df)
        # is_weekend should be 0 or 1
        assert set(result["is_weekend"].unique()).issubset({0, 1})

    def test_target_is_binary(self):
        df = _make_skill_df(days=60)
        result = build_features_for_skill(df)
        valid = result.dropna(subset=["target_trending_up"])
        assert set(valid["target_trending_up"].unique()).issubset({0.0, 1.0})

    def test_short_series_handled(self):
        """A very short series should still produce a DataFrame (with NaNs)."""
        df = _make_skill_df(days=10)
        result = build_features_for_skill(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 10

    def test_feature_cols_constant(self):
        """FEATURE_COLS should have exactly 14 features."""
        assert len(FEATURE_COLS) == 14
        assert "momentum_7d_30d" in FEATURE_COLS
        assert "count" in FEATURE_COLS
