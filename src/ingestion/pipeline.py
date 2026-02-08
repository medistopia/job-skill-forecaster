"""
Job posting ingestion pipeline.
Handles parsing, skill extraction, and database insertion.
"""
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Set
from dataclasses import dataclass

from database import Database
from src.ingestion.skill_extraction import get_skill_extractor


@dataclass
class JobPosting:
    """Represents a job posting."""
    source: str
    url: str
    title: str
    company: Optional[str]
    location: Optional[str]
    posted_at: Optional[datetime]
    description_text: Optional[str]
    scraped_at: Optional[datetime] = None
    
    def __post_init__(self):
        if self.scraped_at is None:
            self.scraped_at = datetime.now()


class IngestionPipeline:
    """Pipeline for ingesting job postings into database."""
    
    def __init__(self):
        """Initialize pipeline with skill extractor."""
        self.skill_extractor = get_skill_extractor()
        Database.initialize()
    
    def ingest_posting(self, posting: JobPosting) -> int:
        """
        Ingest a single job posting.
        
        Args:
            posting: JobPosting object
        
        Returns:
            ID of inserted job posting
        """
        with Database.get_cursor() as cursor:
            # Insert job posting
            cursor.execute("""
                INSERT INTO job_postings 
                (source, url, title, company, location, posted_at, scraped_at, description_text)
                VALUES (%(source)s, %(url)s, %(title)s, %(company)s, %(location)s, 
                        %(posted_at)s, %(scraped_at)s, %(description_text)s)
                ON CONFLICT (url) DO UPDATE
                SET 
                    title = EXCLUDED.title,
                    company = EXCLUDED.company,
                    location = EXCLUDED.location,
                    description_text = EXCLUDED.description_text,
                    updated_at = CURRENT_TIMESTAMP
                RETURNING id
            """, {
                'source': posting.source,
                'url': posting.url,
                'title': posting.title,
                'company': posting.company,
                'location': posting.location,
                'posted_at': posting.posted_at,
                'scraped_at': posting.scraped_at,
                'description_text': posting.description_text
            })
            
            posting_id = cursor.fetchone()['id']
            
            # Extract skills from description
            if posting.description_text:
                desc_skills = self.skill_extractor.extract_skill_names(posting.description_text) or []
                title_skills = self.skill_extractor.extract_skill_names(posting.title) or []
                
                # Also extract from title
                skills = set(desc_skills)
                skills.update(title_skills)
                
                # Insert skills
                self._insert_skills(cursor, posting_id, skills)
            
            return posting_id
    
    def ingest_batch(self, postings: List[JobPosting]) -> Dict[str, int]:
        """
        Ingest multiple job postings.
        
        Args:
            postings: List of JobPosting objects
        
        Returns:
            Dictionary with ingestion statistics
        """
        stats = {
            'total': len(postings),
            'inserted': 0,
            'failed': 0,
            'skills_extracted': 0
        }
        
        for posting in postings:
            try:
                posting_id = self.ingest_posting(posting)
                stats['inserted'] += 1
                
                # Count skills for this posting
                with Database.get_cursor() as cursor:
                    cursor.execute("""
                        SELECT COUNT(*) as count
                        FROM job_posting_skills
                        WHERE posting_id = %s
                    """, (posting_id,))
                    stats['skills_extracted'] += cursor.fetchone()['count']
                
            except Exception as e:
                print(f"Error ingesting posting {posting.url}: {e}")
                stats['failed'] += 1
        
        return stats
    
    def _insert_skills(self, cursor, posting_id: int, skills: Set[str]):
        """
        Insert skills for a job posting.
        
        Args:
            cursor: Database cursor
            posting_id: ID of job posting
            skills: Set of skill names
        """
        for skill_name in skills:
            # Insert skill if it doesn't exist
            cursor.execute("""
                INSERT INTO skills (skill_name)
                VALUES (%s)
                ON CONFLICT (skill_name) DO NOTHING
                RETURNING id
            """, (skill_name,))
            
            result = cursor.fetchone()
            if result:
                skill_id = result['id']
            else:
                # Skill already exists, get its ID
                cursor.execute("""
                    SELECT id FROM skills WHERE skill_name = %s
                """, (skill_name,))
                skill_id = cursor.fetchone()['id']
            
            # Link skill to posting
            cursor.execute("""
                INSERT INTO job_posting_skills (posting_id, skill_id)
                VALUES (%s, %s)
                ON CONFLICT (posting_id, skill_id) DO NOTHING
            """, (posting_id, skill_id))
    
    def get_stats(self) -> Dict[str, int]:
        """
        Get database statistics.
        
        Returns:
            Dictionary with current database counts
        """
        stats = {}
        
        with Database.get_cursor() as cursor:
            # Count job postings
            cursor.execute("SELECT COUNT(*) as count FROM job_postings")
            stats['total_postings'] = cursor.fetchone()['count']
            
            # Count unique skills
            cursor.execute("SELECT COUNT(*) as count FROM skills")
            stats['unique_skills'] = cursor.fetchone()['count']
            
            # Count skill associations
            cursor.execute("SELECT COUNT(*) as count FROM job_posting_skills")
            stats['skill_associations'] = cursor.fetchone()['count']
            
            # Get date range
            cursor.execute("""
                SELECT 
                    MIN(scraped_at) as first_scraped,
                    MAX(scraped_at) as last_scraped
                FROM job_postings
            """)
            result = cursor.fetchone()
            stats['first_scraped'] = result['first_scraped']
            stats['last_scraped'] = result['last_scraped']
        
        return stats


if __name__ == '__main__':
    # Example usage
    pipeline = IngestionPipeline()
    
    # Create sample postings
    sample_postings = [
        JobPosting(
            source='example',
            url='https://example.com/job1',
            title='Senior Machine Learning Engineer',
            company='Tech Corp',
            location='San Francisco, CA',
            posted_at=datetime.now(),
            description_text="""
                We're seeking a Senior ML Engineer with expertise in Python, TensorFlow, 
                and PyTorch. Experience with AWS, Docker, and Kubernetes required.
                Strong SQL skills (PostgreSQL preferred) and REST API development.
            """
        ),
        JobPosting(
            source='example',
            url='https://example.com/job2',
            title='Full Stack Developer - React/Node.js',
            company='Startup Inc',
            location='Remote',
            posted_at=datetime.now(),
            description_text="""
                Looking for a full-stack developer proficient in React, Node.js, 
                and Express. MongoDB experience required. Familiarity with Docker 
                and CI/CD pipelines (GitHub Actions) is a plus.
            """
        )
    ]
    
    # Ingest postings
    stats = pipeline.ingest_batch(sample_postings)
    print("\nIngestion Results:")
    print(f"  Total: {stats['total']}")
    print(f"  Inserted: {stats['inserted']}")
    print(f"  Failed: {stats['failed']}")
    print(f"  Skills Extracted: {stats['skills_extracted']}")
    
    # Show database stats
    db_stats = pipeline.get_stats()
    print("\nDatabase Statistics:")
    print(f"  Total Postings: {db_stats['total_postings']}")
    print(f"  Unique Skills: {db_stats['unique_skills']}")
    print(f"  Skill Associations: {db_stats['skill_associations']}")
    print(f"  First Scraped: {db_stats['first_scraped']}")
    print(f"  Last Scraped: {db_stats['last_scraped']}")