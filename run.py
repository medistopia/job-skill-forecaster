"""
Main entry point for the Job Skill Forecaster.

Usage:
    python run.py              # Run full pipeline (seed + train + start API)
    python run.py --seed       # Seed historical data only
    python run.py --train      # Train model only
    python run.py --api        # Start API only
    python run.py --stats      # Show current data/model stats
"""
import sys
import io
import argparse
import subprocess
from pathlib import Path

# Fix Windows encoding
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_seed():
    print("=" * 60)
    print("  STEP 1: Seeding historical data (90 days)")
    print("=" * 60)
    from scripts.seed_historical_data import seed_data
    seed_data(90)
    print()


def run_train():
    print("=" * 60)
    print("  STEP 2: Training baseline model")
    print("=" * 60)
    from src.models.baseline_model import main as train_main
    train_main()
    print()


def run_api(port=8080):
    print("=" * 60)
    print(f"  STEP 3: Starting API on http://127.0.0.1:{port}")
    print(f"  Interactive docs: http://127.0.0.1:{port}/docs")
    print("  Press Ctrl+C to stop")
    print("=" * 60)
    print()
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="127.0.0.1",
        port=port,
        reload=True,
    )


def run_stats():
    print("=" * 60)
    print("  JOB SKILL FORECASTER - STATUS")
    print("=" * 60)
    print()

    from database import Database
    Database.initialize()

    with Database.get_cursor() as cursor:
        cursor.execute("SELECT COUNT(*) as cnt FROM skill_daily_counts")
        count = cursor.fetchone()["cnt"]
        print(f"  Data points in DB: {count}")

        cursor.execute("SELECT COUNT(DISTINCT skill_id) as cnt FROM skill_daily_counts")
        print(f"  Skills tracked:    {cursor.fetchone()['cnt']}")

        cursor.execute("SELECT MIN(date) as d FROM skill_daily_counts")
        min_d = cursor.fetchone()["d"]
        cursor.execute("SELECT MAX(date) as d FROM skill_daily_counts")
        max_d = cursor.fetchone()["d"]
        print(f"  Date range:        {min_d} to {max_d}")

    # Check for trained model
    models_dir = PROJECT_ROOT / "models"
    model_files = sorted(models_dir.glob("baseline_*.joblib"))
    if model_files:
        print(f"  Trained model:     {model_files[-1].name}")
        metrics_files = sorted(models_dir.glob("metrics_*.json"))
        if metrics_files:
            import json
            with open(metrics_files[-1]) as f:
                m = json.load(f)
            print(f"  Accuracy:          {m.get('accuracy', 'N/A')}")
            print(f"  F1:                {m.get('f1', 'N/A')}")
            print(f"  ROC AUC:           {m.get('roc_auc', 'N/A')}")
    else:
        print("  Trained model:     None (run: python run.py --train)")

    Database.close()
    print()


def run_full(port=8080):
    """Run the complete pipeline: seed → train → API."""
    from database import Database
    Database.initialize()

    # Check if data exists
    with Database.get_cursor() as cursor:
        cursor.execute("SELECT COUNT(*) as cnt FROM skill_daily_counts")
        count = cursor.fetchone()["cnt"]
    Database.close()

    if count < 100:
        run_seed()
    else:
        print(f"  Data already seeded ({count} records). Skipping.\n")

    # Check if model exists
    models_dir = PROJECT_ROOT / "models"
    model_files = list(models_dir.glob("baseline_*.joblib"))
    if not model_files:
        run_train()
    else:
        print(f"  Model already trained ({model_files[-1].name}). Skipping.")
        print(f"  To retrain: python run.py --train\n")

    run_api(port=port)


def main():
    parser = argparse.ArgumentParser(description="Job Skill Forecaster")
    parser.add_argument("--seed", action="store_true", help="Seed historical data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--api", action="store_true", help="Start the API server")
    parser.add_argument("--stats", action="store_true", help="Show current stats")
    parser.add_argument("--port", type=int, default=8080, help="API port (default: 8080)")
    args = parser.parse_args()

    # If no flags, run everything
    if not any([args.seed, args.train, args.api, args.stats]):
        run_full(port=args.port)
        return

    if args.seed:
        run_seed()
    if args.train:
        run_train()
    if args.stats:
        run_stats()
    if args.api:
        run_api(port=args.port)


if __name__ == "__main__":
    main()
