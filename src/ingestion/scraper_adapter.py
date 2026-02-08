"""
Adapter to integrate existing tech-job-scraper with the forecasting pipeline.
This script shows how to connect your existing scraper to this database.
"""
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import json



from src.ingestion.pipeline import IngestionPipeline, JobPosting


class JobScraperAdapter:
    """
    Adapter to convert your existing scraper output into the forecasting pipeline.
    
    Your existing scraper (tech-job-scraper) likely outputs data in a certain format.
    This adapter transforms that into JobPosting objects for ingestion.
    """
    
    def __init__(self):
        """Initialize adapter with ingestion pipeline."""
        self.pipeline = IngestionPipeline()
    
    def from_dict(self, job_data: Dict) -> JobPosting:
        """
        Convert a dictionary from your scraper into a JobPosting.
        
        Args:
            job_data: Dictionary with job information
                Expected keys: title, company, location, url, description, etc.
        
        Returns:
            JobPosting object
        """
        return JobPosting(
            source=job_data.get("source", "unknown"),
            url=job_data.get("url", ""),
            title=job_data.get("title", ""),
            company=job_data.get("company"),
            location=job_data.get("location"),
            posted_at=self._parse_datetime(job_data.get("posted_at")),
            description_text=job_data.get("description", ""),
            scraped_at=(
                self._parse_datetime(job_data.get("scraped_at"))
                or datetime(2026, 2, 7, 12, 0, 0)
            ),
        )

    
    def from_csv(self, csv_path: str) -> List[JobPosting]:
        """
        Load job postings from a CSV file (common scraper output format).
        
        Args:
            csv_path: Path to CSV file
        
        Returns:
            List of JobPosting objects
        """
        import pandas as pd # Make pandas optional for users who don't need CSV support
        
        df = pd.read_csv(csv_path)
        postings = []
        
        for _, row in df.iterrows():
            posting = self.from_dict(row.to_dict())
            postings.append(posting)
        
        return postings
    
    def from_json(self, json_path: str) -> List[JobPosting]:
        """
        Load job postings from a JSON file.
        
        Args:
            json_path: Path to JSON file
        
        Returns:
            List of JobPosting objects
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Handle both list of jobs and dict with 'jobs' key
        if isinstance(data, dict) and 'jobs' in data:
            jobs = data['jobs']
        else:
            jobs = data
        
        return [self.from_dict(job) for job in jobs]
    
    def ingest_from_file(self, file_path: str) -> Dict[str, int]:
        """
        Ingest job postings from a file (auto-detect format).
        
        Args:
            file_path: Path to CSV or JSON file
        
        Returns:
            Ingestion statistics
        """
        file_path = Path(file_path)
        
        if file_path.suffix == '.csv':
            postings = self.from_csv(str(file_path))
        elif file_path.suffix == '.json':
            postings = self.from_json(str(file_path))
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        print(f"Loaded {len(postings)} postings from {file_path}")
        return self.pipeline.ingest_batch(postings)
    
    def _parse_datetime(self, value) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            s = value.strip()
            if not s:
                return None
        # Try ISO first: "2026-02-07T00:00:00"
        try:
            return datetime.fromisoformat(s)
        except ValueError:
            pass
        # Fallbacks
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return None



def create_sample_data():
    """
    Create deterministic sample data file for testing.
    """
    sample_jobs = [
        {
            "source": "indeed",
            "url": "https://www.indeed.com/viewjob?jk=sample1",
            "title": "Senior Machine Learning Engineer",
            "company": "AI Innovations Inc",
            "location": "San Francisco, CA",
            "posted_at": "2025-02-01",
            "scraped_at": "2026-02-07T12:00:00",
            "description": (
                "We are seeking a Senior Machine Learning Engineer with 5+ years of experience.\n\n"
                "Required Skills:\n"
                "- Python, TensorFlow, PyTorch\n"
                "- AWS, Docker, Kubernetes\n"
                "- SQL databases (PostgreSQL preferred)\n"
                "- REST API design\n"
                "- Git version control\n\n"
                "Responsibilities:\n"
                "- Design and implement ML models for production\n"
                "- Build scalable data pipelines\n"
                "- Collaborate with cross-functional teams\n"
            ),
        },
        {
            "source": "linkedin",
            "url": "https://www.linkedin.com/jobs/view/sample2",
            "title": "Full Stack Developer",
            "company": "Web Solutions LLC",
            "location": "Remote",
            "posted_at": "2025-02-02",
            "scraped_at": "2026-02-07T12:00:00",
            "description": (
                "Looking for a Full Stack Developer to join our growing team.\n\n"
                "Tech Stack:\n"
                "- Frontend: React, TypeScript, Tailwind CSS\n"
                "- Backend: Node.js, Express, FastAPI\n"
                "- Database: MongoDB, Redis\n"
                "- DevOps: Docker, GitHub Actions\n\n"
                "Nice to have:\n"
                "- Experience with Next.js\n"
                "- GraphQL knowledge\n"
                "- AWS deployment experience\n"
            ),
        },
        {
            "source": "dice",
            "url": "https://www.dice.com/job-detail/sample3",
            "title": "Data Engineer",
            "company": "Data Corp",
            "location": "New York, NY",
            "posted_at": "2025-02-03",
            "scraped_at": "2026-02-07T12:00:00",
            "description": (
                "Data Engineer needed for our analytics team.\n\n"
                "Requirements:\n"
                "- Python, Spark, Airflow\n"
                "- SQL (PostgreSQL, Snowflake)\n"
                "- AWS (S3, Redshift, EMR)\n"
                "- dbt for data transformation\n"
                "- Experience with data warehousing\n\n"
                "Bonus:\n"
                "- Terraform experience\n"
                "- Real-time streaming (Kafka)\n"
            ),
        },
    ]

    output_file = Path(__file__).parent.parent.parent / "sample_jobs.json"
    with open(output_file, "w", encoding="utf-8") as f:
        import json
        json.dump({"jobs": sample_jobs}, f, indent=2)

    print(f"Created sample data: {output_file}")
    return output_file


def main():
    """Example usage of the adapter."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Integrate scraper data with forecasting pipeline')
    parser.add_argument(
        '--file',
        type=str,
        help='Path to CSV or JSON file with scraped jobs'
    )
    parser.add_argument(
        '--create-sample',
        action='store_true',
        help='Create sample data file for testing'
    )
    
    args = parser.parse_args()
    
    adapter = JobScraperAdapter()
    
    if args.create_sample:
        sample_file = create_sample_data()
        print("\nNow run: python src/ingestion/scraper_adapter.py --file sample_jobs.json\n")
        return
    
    if args.file:
        stats = adapter.ingest_from_file(args.file)
        print("\n" + "="*50)
        print("Ingestion Complete!")
        print("="*50)
        print(f"Total Jobs: {stats['total']}")
        print(f"Successfully Inserted: {stats['inserted']}")
        print(f"Failed: {stats['failed']}")
        print(f"Skills Extracted: {stats['skills_extracted']}")
        print("="*50 + "\n")
        
        # Show database stats
        db_stats = adapter.pipeline.get_stats()
        print("Database Statistics:")
        print(f"  Total Postings: {db_stats['total_postings']}")
        print(f"  Unique Skills: {db_stats['unique_skills']}")
        print(f"  Skill Associations: {db_stats['skill_associations']}")
        print()
        
        # Suggest next steps
        print("Next Steps:")
        print("  1. Run aggregation: python src/ingestion/daily_aggregation.py --all")
        print("  2. View stats: python src/ingestion/daily_aggregation.py --stats")
        print()
    else:
        print("Usage:")
        print("  Create sample data: python src/ingestion/scraper_adapter.py --create-sample")
        print("  Ingest from file:   python src/ingestion/scraper_adapter.py --file data.json")


if __name__ == '__main__':
    # Make pandas import optional
    try:
        import pandas as pd
    except ImportError:
        print("Warning: pandas not installed. CSV import will not work.")
        print("Install with: pip install pandas")
    
    main()