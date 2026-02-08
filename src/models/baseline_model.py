"""
Baseline model for skill trend prediction.

Uses XGBoost (with scikit-learn fallback) to predict whether a skill
will trend up (>10% increase in 7-day average) over the next week.

Evaluation uses temporal cross-validation:
  - Train on days 1..N
  - Test on days N+1..N+7
  - Slide forward and repeat
"""
import sys, io

# Wrap stdout only when running directly (not under pytest)
if __name__ == "__main__":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, roc_auc_score
)
from sklearn.model_selection import TimeSeriesSplit
import joblib
import json
from datetime import datetime

from src.features.feature_builder import build_full_feature_matrix, FEATURE_COLS

# Optional MLflow integration
try:
    import mlflow
    import mlflow.sklearn
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def temporal_train_test_split(df: pd.DataFrame, test_days: int = 14):
    """
    Split data temporally: last `test_days` days for test, rest for train.
    This prevents data leakage from future data.
    """
    cutoff = df["date"].max() - pd.Timedelta(days=test_days)
    train = df[df["date"] <= cutoff].copy()
    test = df[df["date"] > cutoff].copy()
    return train, test


def train_baseline_model(df: pd.DataFrame, test_days: int = 14):
    """
    Train and evaluate a baseline gradient boosting model.

    Returns:
        model: trained model
        metrics: dict of evaluation metrics
        test_predictions: DataFrame with predictions
    """
    train_df, test_df = temporal_train_test_split(df, test_days=test_days)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["target_trending_up"].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df["target_trending_up"].values

    print(f"Train: {len(train_df)} samples ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"Test:  {len(test_df)} samples ({test_df['date'].min().date()} to {test_df['date'].max().date()})")
    print(f"Train target dist: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"Test  target dist: {pd.Series(y_test).value_counts().to_dict()}")
    print()

    # Try XGBoost first, fall back to sklearn GradientBoosting
    try:
        from xgboost import XGBClassifier
        model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
        )
        model_name = "XGBoost"
    except ImportError:
        print("XGBoost not installed, using sklearn GradientBoostingClassifier")
        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
        model_name = "GradientBoosting"

    print(f"Training {model_name}...")
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "test_days": test_days,
        "timestamp": datetime.now().isoformat(),
    }

    try:
        metrics["roc_auc"] = round(roc_auc_score(y_test, y_pred_proba), 4)
    except ValueError:
        metrics["roc_auc"] = None

    print(f"\n{'='*50}")
    print(f"  {model_name} EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    if metrics["roc_auc"]:
        print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
    print(f"{'='*50}")

    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["stable/down", "trending_up"]))

    # Feature importance
    if hasattr(model, "feature_importances_"):
        importances = list(zip(FEATURE_COLS, model.feature_importances_))
        importances.sort(key=lambda x: x[1], reverse=True)
        print("Top 10 Feature Importances:")
        for feat, imp in importances[:10]:
            print(f"  {feat:25s}  {imp:.4f}")
        metrics["feature_importances"] = {f: round(float(i), 4) for f, i in importances}

    # Build predictions DataFrame
    test_predictions = test_df[["date", "skill_name", "count", "target_trending_up"]].copy()
    test_predictions["predicted"] = y_pred
    test_predictions["predicted_proba"] = y_pred_proba

    return model, metrics, test_predictions


def temporal_cross_validation(df: pd.DataFrame, n_splits: int = 5):
    """
    Walk-forward cross-validation for time series.
    Splits data into folds, always training on past and testing on future.
    """
    dates = sorted(df["date"].unique())
    n_dates = len(dates)
    fold_size = n_dates // (n_splits + 1)

    all_metrics = []

    for fold in range(n_splits):
        train_end_idx = (fold + 1) * fold_size + fold_size
        test_end_idx = min(train_end_idx + fold_size, n_dates)

        if train_end_idx >= n_dates or test_end_idx > n_dates:
            break

        train_end_date = dates[train_end_idx - 1]
        test_end_date = dates[test_end_idx - 1]

        train_df = df[df["date"] <= train_end_date]
        test_df = df[(df["date"] > train_end_date) & (df["date"] <= test_end_date)]

        if len(test_df) == 0 or test_df["target_trending_up"].nunique() < 2:
            continue

        X_train = train_df[FEATURE_COLS].values
        y_train = train_df["target_trending_up"].values
        X_test = test_df[FEATURE_COLS].values
        y_test = test_df["target_trending_up"].values

        try:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=42, eval_metric="logloss",
            )
        except ImportError:
            model = GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42,
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        fold_metrics = {
            "fold": fold + 1,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        }
        all_metrics.append(fold_metrics)
        print(f"  Fold {fold+1}: acc={fold_metrics['accuracy']:.4f}  f1={fold_metrics['f1']:.4f}  "
              f"train={fold_metrics['train_size']}  test={fold_metrics['test_size']}")

    if all_metrics:
        avg = {
            "avg_accuracy": round(np.mean([m["accuracy"] for m in all_metrics]), 4),
            "avg_f1": round(np.mean([m["f1"] for m in all_metrics]), 4),
            "avg_precision": round(np.mean([m["precision"] for m in all_metrics]), 4),
            "avg_recall": round(np.mean([m["recall"] for m in all_metrics]), 4),
            "std_accuracy": round(np.std([m["accuracy"] for m in all_metrics]), 4),
            "std_f1": round(np.std([m["f1"] for m in all_metrics]), 4),
        }
        print(f"\n  Average: acc={avg['avg_accuracy']:.4f} (+/- {avg['std_accuracy']:.4f})  "
              f"f1={avg['avg_f1']:.4f} (+/- {avg['std_f1']:.4f})")
        return all_metrics, avg

    return all_metrics, {}


def save_model(model, metrics: dict, output_dir: str = None):
    """Save trained model and metrics."""
    if output_dir is None:
        output_dir = Path(__file__).parent.parent.parent / "models"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_path = output_dir / f"baseline_{timestamp}.joblib"
    joblib.dump(model, model_path)
    print(f"\nModel saved: {model_path}")

    metrics_path = output_dir / f"metrics_{timestamp}.json"
    # Make metrics JSON serializable
    clean_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            clean_metrics[k] = {str(kk): float(vv) if isinstance(vv, (np.floating, float)) else vv for kk, vv in v.items()}
        elif isinstance(v, (np.floating, np.integer)):
            clean_metrics[k] = float(v)
        else:
            clean_metrics[k] = v

    with open(metrics_path, "w") as f:
        json.dump(clean_metrics, f, indent=2)
    print(f"Metrics saved: {metrics_path}")

    return model_path, metrics_path


def main():
    print("=" * 60)
    print("  JOB SKILL FORECASTER - BASELINE MODEL TRAINING")
    print("=" * 60)
    print()

    # Build features
    print("Building feature matrix...")
    df = build_full_feature_matrix()
    print()

    # Optional: start MLflow run
    mlflow_run = None
    if HAS_MLFLOW:
        try:
            mlflow.set_experiment("skill-trend-forecaster")
            mlflow_run = mlflow.start_run(run_name=f"baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            print("MLflow tracking enabled")
        except Exception as e:
            print(f"MLflow not available (run without it): {e}")
            mlflow_run = None

    # Train and evaluate
    model, metrics, predictions = train_baseline_model(df, test_days=14)

    # Cross-validation
    print("\nTemporal Cross-Validation (walk-forward):")
    cv_metrics, cv_avg = temporal_cross_validation(df, n_splits=4)
    if cv_avg:
        metrics["cv_avg_accuracy"] = cv_avg["avg_accuracy"]
        metrics["cv_avg_f1"] = cv_avg["avg_f1"]

    # Save model
    model_path, metrics_path = save_model(model, metrics)

    # Log to MLflow if available
    if HAS_MLFLOW and mlflow_run:
        try:
            mlflow.log_params({
                "model_type": metrics.get("model", "unknown"),
                "test_days": metrics.get("test_days", 14),
                "train_samples": metrics.get("train_samples", 0),
                "test_samples": metrics.get("test_samples", 0),
                "features": ",".join(FEATURE_COLS),
            })
            mlflow.log_metrics({
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics.get("roc_auc", 0) or 0,
                "cv_avg_accuracy": metrics.get("cv_avg_accuracy", 0),
                "cv_avg_f1": metrics.get("cv_avg_f1", 0),
            })
            mlflow.sklearn.log_model(model, "model")
            mlflow.log_artifact(str(metrics_path))
            mlflow.end_run()
            print("MLflow run logged successfully")
        except Exception as e:
            print(f"MLflow logging failed (non-critical): {e}")
            try:
                mlflow.end_run()
            except Exception:
                pass

    # Show top predictions
    print("\nTop predicted trending skills (next 7 days):")
    latest = predictions[predictions["date"] == predictions["date"].max()]
    top_trending = latest.sort_values("predicted_proba", ascending=False).head(10)
    for _, row in top_trending.iterrows():
        status = "UP" if row["predicted"] == 1 else "  "
        print(f"  {status} {row['skill_name']:20s}  prob={row['predicted_proba']:.3f}  "
              f"current_count={int(row['count'])}")

    print(f"\nDone! Model at {model_path}")


if __name__ == "__main__":
    main()
