"""
Seed realistic historical data into skill_daily_counts for model development.
Simulates 90 days of job market data with realistic trends.

Run ONCE to bootstrap your database with enough data for feature engineering.
After this, real scraper data will take over.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import random
from datetime import datetime, timedelta
from database import Database


# Realistic skill profiles: (base_daily_count, trend_direction, volatility)
SKILL_PROFILES = {
    "python":           (45, 0.05, 3),
    "javascript":       (40, -0.02, 4),
    "typescript":       (30, 0.15, 3),
    "react":            (35, 0.03, 4),
    "sql":              (38, 0.01, 2),
    "aws":              (32, 0.04, 3),
    "docker":           (28, 0.06, 2),
    "kubernetes":       (18, 0.10, 3),
    "java":             (30, -0.03, 3),
    "c++":              (15, -0.01, 2),
    "machine learning": (22, 0.12, 4),
    "pytorch":          (14, 0.18, 3),
    "tensorflow":       (16, -0.05, 3),
    "rust":             (8,  0.20, 2),
    "go":               (12, 0.08, 2),
    "fastapi":          (10, 0.15, 2),
    "django":           (14, -0.02, 2),
    "node.js":          (25, 0.01, 3),
    "postgresql":       (20, 0.05, 2),
    "mongodb":          (15, -0.03, 2),
    "redis":            (12, 0.03, 2),
    "spark":            (14, 0.02, 3),
    "airflow":          (11, 0.06, 2),
    "dbt":              (8,  0.12, 2),
    "terraform":        (10, 0.08, 2),
    "graphql":          (9,  0.04, 2),
    "linux":            (22, 0.01, 2),
    "git":              (35, 0.01, 1),
    "scikit-learn":     (12, 0.03, 2),
    "pandas":           (18, 0.02, 2),
    "numpy":            (16, 0.01, 2),
    "llm":              (5,  0.25, 3),
    "langchain":        (3,  0.30, 2),
    "rag":              (2,  0.28, 2),
    "mlflow":           (6,  0.10, 2),
    "ci/cd":            (18, 0.03, 2),
}


def generate_daily_count(day_index, base, trend, volatility):
    """Generate a realistic daily count with trend, seasonality, and noise."""
    trended = base * (1 + trend * day_index / 30)

    day_of_week = day_index % 7
    if day_of_week in (5, 6):
        seasonal_factor = 0.4
    elif day_of_week == 0:
        seasonal_factor = 1.15
    else:
        seasonal_factor = 1.0

    noise = random.gauss(0, volatility)
    spike = random.randint(5, 15) if random.random() < 0.05 else 0

    return int(max(0, trended * seasonal_factor + noise + spike))


def seed_data(days=90):
    """Seed historical data into the database."""
    Database.initialize()

    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days - 1)

    print(f"Seeding {days} days of historical data ({start_date} to {end_date})")
    print(f"Skills: {len(SKILL_PROFILES)}")

    random.seed(42)

    with Database.get_cursor() as cursor:
        for skill_name in SKILL_PROFILES:
            cursor.execute(
                "INSERT INTO skills (skill_name) VALUES (%s) ON CONFLICT (skill_name) DO NOTHING",
                (skill_name,),
            )

        cursor.execute("SELECT id, skill_name FROM skills")
        skill_map = {row["skill_name"]: row["id"] for row in cursor.fetchall()}

        total_records = 0
        for day_idx in range(days):
            current_date = start_date + timedelta(days=day_idx)
            for skill_name, (base, trend, vol) in SKILL_PROFILES.items():
                if skill_name not in skill_map:
                    continue
                count = generate_daily_count(day_idx, base, trend, vol)
                if count <= 0:
                    continue
                cursor.execute(
                    """
                    INSERT INTO skill_daily_counts (date, skill_id, count, created_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (date, skill_id) DO UPDATE SET count = EXCLUDED.count
                    """,
                    (current_date, skill_map[skill_name], count),
                )
                total_records += 1

    print(f"Inserted {total_records} records")

    with Database.get_cursor() as cursor:
        cursor.execute("SELECT COUNT(*) as cnt FROM skill_daily_counts")
        print(f"Total records in skill_daily_counts: {cursor.fetchone()['cnt']}")

        cursor.execute(
            """
            SELECT s.skill_name, SUM(sdc.count) as total,
                   ROUND(AVG(sdc.count)::numeric, 1) as avg_daily
            FROM skill_daily_counts sdc
            JOIN skills s ON sdc.skill_id = s.id
            GROUP BY s.skill_name
            ORDER BY total DESC
            LIMIT 10
            """
        )
        print("\nTop 10 skills by total mentions:")
        for row in cursor.fetchall():
            print(f"  {row['skill_name']:20s}  total={row['total']:>5}  avg/day={row['avg_daily']}")

    Database.close()
    print("\nDone! Ready for feature engineering.")


if __name__ == "__main__":
    seed_data(90)
