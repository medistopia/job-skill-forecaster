"""Tests for the model training and evaluation module."""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.features.feature_builder import FEATURE_COLS


def _make_feature_df(n_skills=5, days=60):
    """Generate a synthetic feature matrix for testing."""
    rows = []
    for skill_idx in range(n_skills):
        for day in range(days):
            date = datetime(2025, 12, 1) + timedelta(days=day)
            base = 20 + skill_idx * 5
            count = max(0, int(base + np.random.normal(0, 3)))
            row = {
                "date": pd.Timestamp(date),
                "skill_name": f"skill_{skill_idx}",
                "skill_id": skill_idx,
                "count": count,
            }
            # Generate feature columns
            for col in FEATURE_COLS:
                if col == "count":
                    continue
                elif col == "day_of_week":
                    row[col] = date.weekday()
                elif col == "is_weekend":
                    row[col] = 1 if date.weekday() >= 5 else 0
                elif col == "momentum_7d_30d":
                    row[col] = 0.95 + np.random.normal(0, 0.05)
                else:
                    row[col] = count + np.random.normal(0, 2)
            # Target
            row["target_trending_up"] = float(np.random.random() > 0.7)
            rows.append(row)
    return pd.DataFrame(rows)


class TestTemporalSplit:

    def test_split_no_leakage(self):
        from src.models.baseline_model import temporal_train_test_split

        df = _make_feature_df(n_skills=3, days=60)
        train, test = temporal_train_test_split(df, test_days=14)

        assert train["date"].max() < test["date"].min(), "Data leakage: train dates overlap test"

    def test_split_sizes(self):
        from src.models.baseline_model import temporal_train_test_split

        df = _make_feature_df(n_skills=3, days=60)
        train, test = temporal_train_test_split(df, test_days=14)

        assert len(train) > 0
        assert len(test) > 0
        assert len(train) + len(test) == len(df)


class TestModelTraining:

    def test_train_produces_model(self):
        from src.models.baseline_model import train_baseline_model

        df = _make_feature_df(n_skills=5, days=60)
        model, metrics, predictions = train_baseline_model(df, test_days=14)

        assert model is not None
        assert "accuracy" in metrics
        assert "f1" in metrics
        assert len(predictions) > 0

    def test_metrics_in_range(self):
        from src.models.baseline_model import train_baseline_model

        df = _make_feature_df(n_skills=5, days=60)
        _, metrics, _ = train_baseline_model(df, test_days=14)

        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1

    def test_predictions_have_probabilities(self):
        from src.models.baseline_model import train_baseline_model

        df = _make_feature_df(n_skills=5, days=60)
        _, _, predictions = train_baseline_model(df, test_days=14)

        assert "predicted_proba" in predictions.columns
        assert predictions["predicted_proba"].between(0, 1).all()
