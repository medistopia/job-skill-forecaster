#!/usr/bin/env python3
"""
Integration smoke test for the Job Skill Forecaster pipeline.
Tests: DB connection → ingestion → skill extraction → aggregation → features → model loading

Usage:
    python test_pipeline.py
"""
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from database import Database
from src.ingestion.scraper_adapter import JobScraperAdapter, create_sample_data
from src.ingestion.daily_aggregation import DailyAggregator


def test_pipeline():
    print("=" * 60)
    print("  JOB SKILL FORECASTER - INTEGRATION TEST")
    print("=" * 60)
    print()

    # 1. DB connection
    print("1. Database connection...")
    Database.initialize()
    with Database.get_cursor() as cursor:
        cursor.execute("SELECT version()")
        v = cursor.fetchone()["version"]
    print(f"   OK - {v[:50]}")
    print()

    # 2. Ingest sample data
    print("2. Ingesting sample job postings...")
    sample_file = create_sample_data()
    adapter = JobScraperAdapter()
    stats = adapter.ingest_from_file(str(sample_file))
    assert stats["inserted"] > 0, "No postings inserted"
    assert stats["skills_extracted"] > 0, "No skills extracted"
    print(f"   Inserted: {stats['inserted']}  Skills extracted: {stats['skills_extracted']}")
    print()

    # 3. Aggregation
    print("3. Running daily aggregation...")
    aggregator = DailyAggregator()
    agg_stats = aggregator.aggregate_all()
    assert agg_stats["total_records"] > 0, "Aggregation produced 0 records"
    print(f"   Dates processed: {agg_stats['dates_processed']}  Records: {agg_stats['total_records']}")
    print()

    # 4. Feature engineering
    print("4. Building features...")
    from src.features.feature_builder import build_full_feature_matrix, FEATURE_COLS
    df = build_full_feature_matrix()
    assert len(df) > 0, "Feature matrix is empty"
    assert all(col in df.columns for col in FEATURE_COLS), "Missing feature columns"
    print(f"   Matrix: {df.shape[0]} rows x {df.shape[1]} columns")
    print()

    # 5. Model loading
    print("5. Checking trained model...")
    models_dir = Path(__file__).parent / "models"
    model_files = sorted(models_dir.glob("baseline_*.joblib"))
    if model_files:
        import joblib
        model = joblib.load(model_files[-1])
        # Quick prediction test
        import numpy as np
        sample_row = df[FEATURE_COLS].dropna().iloc[0].values.reshape(1, -1)
        pred = model.predict_proba(sample_row)[0]
        print(f"   Model: {model_files[-1].name}")
        print(f"   Sample prediction: stable={pred[0]:.3f}  trending={pred[1]:.3f}")
    else:
        print("   No model found (run: python run.py --train)")
    print()

    # 6. Top skills summary
    print("6. Top tracked skills...")
    stats = aggregator.get_aggregation_stats()
    for i, skill in enumerate(stats["top_skills"][:5], 1):
        print(f"   {i}. {skill['skill']:20s} ({skill['count']} total)")
    print()

    Database.close()
    print("=" * 60)
    print("  ALL CHECKS PASSED")
    print("=" * 60)
    print()
    print("Commands:")
    print("  python run.py          # Start everything")
    print("  python run.py --stats  # View current status")
    print("  python run.py --train  # Retrain model")
    print()


if __name__ == "__main__":
    try:
        test_pipeline()
    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
