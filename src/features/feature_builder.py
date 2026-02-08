"""
Feature engineering for skill demand forecasting.

Builds time-series features from skill_daily_counts:
- Lag features (yesterday, 3d ago, 7d ago, 14d ago, 30d ago)
- Rolling means (7d, 14d, 30d)
- Rolling std (7d, 14d)
- Momentum (7d vs 30d ratio)
- Day-of-week encoding
- Target: will count increase by >10% in next 7 days?
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
from database import Database


def load_skill_timeseries() -> pd.DataFrame:
    """
    Load all skill daily counts from DB into a DataFrame.
    Returns: DataFrame with columns [date, skill_id, skill_name, count]
    """
    Database.initialize()
    with Database.get_cursor() as cursor:
        cursor.execute("""
            SELECT sdc.date, sdc.skill_id, s.skill_name, sdc.count
            FROM skill_daily_counts sdc
            JOIN skills s ON sdc.skill_id = s.id
            ORDER BY sdc.date, s.skill_name
        """)
        rows = cursor.fetchall()

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def build_features_for_skill(skill_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features for a single skill's time series.

    Args:
        skill_df: DataFrame with columns [date, count], sorted by date.

    Returns:
        DataFrame with original columns + engineered features + target.
    """
    df = skill_df.sort_values("date").copy()
    df = df.set_index("date").asfreq("D")  # fill missing days

    # Forward-fill then zero-fill any remaining NaN counts
    df["count"] = df["count"].ffill().fillna(0).astype(int)

    # --- Lag features ---
    for lag in [1, 3, 7, 14, 30]:
        df[f"lag_{lag}d"] = df["count"].shift(lag)

    # --- Rolling means ---
    for window in [7, 14, 30]:
        df[f"rolling_mean_{window}d"] = df["count"].rolling(window).mean()

    # --- Rolling std (volatility) ---
    for window in [7, 14]:
        df[f"rolling_std_{window}d"] = df["count"].rolling(window).std()

    # --- Momentum: short-term vs long-term ratio ---
    df["momentum_7d_30d"] = df["rolling_mean_7d"] / df["rolling_mean_30d"].replace(0, np.nan)

    # --- Day of week (0=Mon, 6=Sun) ---
    df["day_of_week"] = df.index.dayofweek

    # --- Is weekend ---
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # --- Target: will the 7-day average increase by >10% in the next 7 days? ---
    future_mean = df["count"].shift(-7).rolling(7).mean()
    current_mean = df["rolling_mean_7d"]
    df["future_7d_mean"] = df["count"].rolling(7).mean().shift(-7)
    df["target_trending_up"] = (
        (df["future_7d_mean"] / current_mean.replace(0, np.nan)) > 1.10
    ).astype(float)

    return df


def build_full_feature_matrix() -> pd.DataFrame:
    """
    Build the complete feature matrix for all skills.

    Returns:
        DataFrame ready for ML training with columns:
        [skill_name, date, count, lag_*, rolling_*, momentum_*, day_of_week,
         is_weekend, target_trending_up]
    """
    raw = load_skill_timeseries()

    all_features = []
    for skill_name, group in raw.groupby("skill_name"):
        skill_df = group[["date", "count"]].copy()
        featured = build_features_for_skill(skill_df)
        featured["skill_name"] = skill_name
        featured["skill_id"] = group["skill_id"].iloc[0]
        all_features.append(featured.reset_index())

    df = pd.concat(all_features, ignore_index=True)

    # Drop rows where we don't have enough history for features or target
    feature_cols = [c for c in df.columns if c.startswith(("lag_", "rolling_", "momentum_"))]
    df = df.dropna(subset=feature_cols + ["target_trending_up"])

    print(f"Feature matrix: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Skills: {df['skill_name'].nunique()}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Target distribution: {df['target_trending_up'].value_counts().to_dict()}")

    return df


# Feature columns used by the model
FEATURE_COLS = [
    "lag_1d", "lag_3d", "lag_7d", "lag_14d", "lag_30d",
    "rolling_mean_7d", "rolling_mean_14d", "rolling_mean_30d",
    "rolling_std_7d", "rolling_std_14d",
    "momentum_7d_30d",
    "day_of_week", "is_weekend",
    "count",
]


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    df = build_full_feature_matrix()
    print(f"\nSample features for 'python':")
    sample = df[df["skill_name"] == "python"].tail(5)
    print(sample[["date", "count", "lag_7d", "rolling_mean_7d", "momentum_7d_30d", "target_trending_up"]].to_string())
