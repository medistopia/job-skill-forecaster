#!/usr/bin/env python3
"""
Setup script for Job Skill Forecaster project.
Initializes database, runs migrations, and validates setup.
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from database import Database, run_migration


def setup_database():
    """Initialize database and run migrations."""
    print("🚀 Setting up Job Skill Forecaster Database\n")
    
    # Check if .env file exists
    env_file = project_root / '.env'
    if not env_file.exists():
        print("⚠️  No .env file found. Creating from .env.example...")
        example_file = project_root / '.env.example'
        if example_file.exists():
            import shutil
            shutil.copy(example_file, env_file)
            print("✅ Created .env file. Please update with your settings.\n")
        else:
            print("❌ .env.example not found. Please create .env manually.\n")
            return False
    
    # Load environment variables
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
        print("✅ Loaded environment variables\n")
    except ImportError:
        print("⚠️  python-dotenv not installed. Using default values.\n")
    
    # Test database connection
    print("📡 Testing database connection...")
    try:
        Database.initialize()
        with Database.get_cursor() as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()['version']
            print(f"✅ Connected to PostgreSQL: {version[:50]}...\n")
    except Exception as e:
        print(f"❌ Database connection failed: {e}\n")
        print("Make sure PostgreSQL is running and credentials are correct.")
        print("If using Docker: docker-compose up -d postgres\n")
        return False
    
    # Run migrations
    print("📝 Running database migrations...")
    migrations_dir = project_root / 'migrations'
    migration_files = sorted(migrations_dir.glob('*.sql'))
    
    if not migration_files:
        print("⚠️  No migration files found.\n")
        return False
    
    for migration_file in migration_files:
        try:
            print(f"  Running {migration_file.name}...")
            run_migration(str(migration_file))
            print(f"  ✅ {migration_file.name} completed")
        except Exception as e:
            print(f"  ❌ {migration_file.name} failed: {e}")
            return False
    
    print("\n✅ All migrations completed successfully\n")
    
    # Verify tables exist
    print("🔍 Verifying database schema...")
    expected_tables = [
        'job_postings',
        'skills',
        'job_posting_skills',
        'skill_daily_counts'
    ]
    
    with Database.get_cursor() as cursor:
        cursor.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public'
            ORDER BY table_name
        """)
        existing_tables = [row['table_name'] for row in cursor.fetchall()]
    
    all_exist = all(table in existing_tables for table in expected_tables)
    
    if all_exist:
        print(f"✅ All {len(expected_tables)} tables created successfully:")
        for table in expected_tables:
            print(f"   • {table}")
        print()
    else:
        print("❌ Some tables are missing:")
        for table in expected_tables:
            status = "✅" if table in existing_tables else "❌"
            print(f"   {status} {table}")
        print()
        return False
    
    Database.close()
    return True


def main():
    """Main setup routine."""
    print("=" * 60)
    print("  JOB SKILL FORECASTER - DATABASE SETUP")
    print("=" * 60)
    print()
    
    success = setup_database()
    
    print("=" * 60)
    if success:
        print("🎉 Setup completed successfully!")
        print()
        print("Next steps:")
        print("  1. Test ingestion: python pipeline.py")
        print("  2. Run aggregation: python daily_aggregation.py --all")
        print("  3. Check stats: python daily_aggregation.py --stats")

    else:
        print("❌ Setup failed. Please check errors above.")
    print("=" * 60)
    print()


if __name__ == '__main__':
    main()