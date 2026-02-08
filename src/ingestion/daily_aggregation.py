"""
Daily aggregation job to populate skill_daily_counts table.
Run this script daily to aggregate skill counts by date.
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta

# TODO (later): remove sys.path hack once database is moved under src/ and imports are standardized
sys.path.append(str(Path(__file__).parent.parent.parent))

from database import Database


class DailyAggregator:
    """Aggregates skill counts by day for time series analysis."""

    def __init__(self):
        """Initialize aggregator."""
        Database.initialize()

    def aggregate_date(self, date: datetime) -> int:
        """
        Aggregate skill counts for a specific date (uses scraped_at field).

        Returns number of rows inserted/updated in skill_daily_counts.
        """
        target_date = date.date()

        with Database.get_cursor() as cursor:
            # Compute counts per skill for this day
            cursor.execute(
                """
                SELECT
                    jps.skill_id AS skill_id,
                    COUNT(*)::INTEGER AS count
                FROM job_postings jp
                JOIN job_posting_skills jps ON jps.posting_id = jp.id
                WHERE DATE(jp.scraped_at) = %s
                GROUP BY jps.skill_id
                """,
                (target_date,),
            )
            rows = cursor.fetchall()

            if not rows:
                return 0

            # Upsert daily counts (one row per skill_id)
            for r in rows:
                cursor.execute(
                    """
                    INSERT INTO skill_daily_counts (date, skill_id, count, created_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (date, skill_id) DO UPDATE
                    SET
                        count = EXCLUDED.count,
                        created_at = CURRENT_TIMESTAMP
                    """,
                    (target_date, r["skill_id"], r["count"]),
                )

            return len(rows)

    def aggregate_date_range(self, start_date: datetime, end_date: datetime) -> dict:
        """
        Aggregate skill counts for a date range (inclusive).

        Returns a dictionary with aggregation statistics.
        """
        stats = {
            "dates_processed": 0,
            "total_records": 0,
            "start_date": start_date.date(),
            "end_date": end_date.date(),
        }

        current_date = start_date
        while current_date <= end_date:
            records = self.aggregate_date(current_date)
            if records > 0:
                stats["dates_processed"] += 1
                stats["total_records"] += records
                print(f"Aggregated {records} skill counts for {current_date.date()}")

            current_date += timedelta(days=1)

        return stats

    def aggregate_all(self) -> dict:
        """
        Aggregate all dates that have job postings.

        Returns a dictionary with aggregation statistics.
        """
        with Database.get_cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    MIN(DATE(scraped_at)) as min_date,
                    MAX(DATE(scraped_at)) as max_date
                FROM job_postings
                """
            )
            result = cursor.fetchone()

            if not result["min_date"] or not result["max_date"]:
                return {
                    "dates_processed": 0,
                    "total_records": 0,
                    "message": "No job postings found",
                }

            start_date = datetime.combine(result["min_date"], datetime.min.time())
            end_date = datetime.combine(result["max_date"], datetime.min.time())

        return self.aggregate_date_range(start_date, end_date)

    def get_aggregation_stats(self) -> dict:
        """
        Get statistics about current aggregations.

        Returns a dictionary with aggregation statistics.
        """
        stats = {}

        with Database.get_cursor() as cursor:
            cursor.execute("SELECT COUNT(*) as count FROM skill_daily_counts")
            stats["total_aggregated_records"] = cursor.fetchone()["count"]

            cursor.execute(
                """
                SELECT
                    MIN(date) as first_date,
                    MAX(date) as last_date
                FROM skill_daily_counts
                """
            )
            result = cursor.fetchone()
            stats["first_date"] = result["first_date"]
            stats["last_date"] = result["last_date"]

            cursor.execute("SELECT COUNT(DISTINCT date) as count FROM skill_daily_counts")
            stats["unique_days"] = cursor.fetchone()["count"]

            cursor.execute(
                """
                SELECT AVG(count)::INTEGER as avg_count
                FROM skill_daily_counts
                """
            )
            stats["avg_skills_per_day"] = cursor.fetchone()["avg_count"]

            cursor.execute(
                """
                SELECT
                    s.skill_name,
                    SUM(sdc.count) as total_count
                FROM skill_daily_counts sdc
                JOIN skills s ON sdc.skill_id = s.id
                GROUP BY s.skill_name
                ORDER BY total_count DESC
                LIMIT 10
                """
            )
            stats["top_skills"] = [
                {"skill": row["skill_name"], "count": row["total_count"]}
                for row in cursor.fetchall()
            ]

        return stats


def main():
    """Main entry point for daily aggregation."""
    import argparse

    parser = argparse.ArgumentParser(description="Aggregate daily skill counts")
    parser.add_argument(
        "--date",
        type=str,
        help="Specific date to aggregate (YYYY-MM-DD). Defaults to yesterday.",
    )
    parser.add_argument("--all", action="store_true", help="Aggregate all dates")
    parser.add_argument("--stats", action="store_true", help="Show aggregation statistics")

    args = parser.parse_args()

    aggregator = DailyAggregator()

    if args.stats:
        stats = aggregator.get_aggregation_stats()
        print("\nAggregation Statistics:")
        print(f"  Total Records: {stats['total_aggregated_records']}")
        print(f"  Unique Days: {stats['unique_days']}")
        print(f"  Date Range: {stats['first_date']} to {stats['last_date']}")
        print(f"  Avg Skills/Day: {stats['avg_skills_per_day']}")
        print("\n  Top 10 Skills:")
        for skill in stats["top_skills"]:
            print(f"    {skill['skill']:20s} {skill['count']:5d}")
        return

    if args.all:
        print("Aggregating all dates...")
        stats = aggregator.aggregate_all()
        print(f"\nAggregated {stats['total_records']} records across {stats['dates_processed']} dates")
        print(f"Date range: {stats.get('start_date')} to {stats.get('end_date')}")
        return

    # Default: aggregate yesterday
    if args.date:
        target_date = datetime.strptime(args.date, "%Y-%m-%d")
    else:
        target_date = datetime.now() - timedelta(days=1)

    print(f"Aggregating skills for {target_date.date()}...")
    records = aggregator.aggregate_date(target_date)
    print(f"Inserted/updated {records} skill count records")


if __name__ == "__main__":
    main()
