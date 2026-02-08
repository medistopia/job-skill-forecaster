"""
Database configuration and connection management (psycopg v3).
"""
import os
from dataclasses import dataclass
from typing import Optional
from contextlib import contextmanager

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


@dataclass
class DatabaseConfig:
    """Database configuration from environment variables."""
    host: str = os.getenv("DB_HOST", "localhost")
    port: int = int(os.getenv("DB_PORT", "5432"))
    dbname: str = os.getenv("DB_NAME", "job_skills_db")
    user: str = os.getenv("DB_USER", "postgres")
    password: str = os.getenv("DB_PASSWORD", "postgres")
    min_connections: int = int(os.getenv("DB_MIN_CONN", "1"))
    max_connections: int = int(os.getenv("DB_MAX_CONN", "10"))

    def conninfo(self) -> str:
        # psycopg v3 pool accepts conninfo string
        return (
            f"host={self.host} port={self.port} dbname={self.dbname} "
            f"user={self.user} password={self.password}"
        )

    def connection_string(self) -> str:
        # Optional convenience if you ever want DATABASE_URL style
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.dbname}"


class Database:
    """Database connection pool manager (psycopg v3)."""

    _pool: Optional[ConnectionPool] = None
    _config: Optional[DatabaseConfig] = None

    @classmethod
    def initialize(cls, config: Optional[DatabaseConfig] = None):
        """Initialize connection pool."""
        if cls._pool is not None:
            return

        cls._config = config or DatabaseConfig()

        cls._pool = ConnectionPool(
            conninfo=cls._config.conninfo(),
            min_size=cls._config.min_connections,
            max_size=cls._config.max_connections,
            timeout=10,
            kwargs={"row_factory": dict_row},
        )

    @classmethod
    def close(cls):
        """Close all connections in pool."""
        if cls._pool is not None:
            cls._pool.close()
            cls._pool = None

    @classmethod
    @contextmanager
    def get_connection(cls):
        """Get database connection from pool."""
        if cls._pool is None:
            cls.initialize()

        assert cls._pool is not None
        with cls._pool.connection() as conn:
            yield conn

    @classmethod
    @contextmanager
    def get_cursor(cls):
        """Get database cursor from pool with dict rows."""
        with cls.get_connection() as conn:
            with conn.cursor() as cursor:
                try:
                    yield cursor
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise


def run_migration(migration_file: str):
    """Run a SQL migration file."""
    with open(migration_file, "r", encoding="utf-8") as f:
        sql = f.read()

    with Database.get_cursor() as cursor:
        cursor.execute(sql)

    print(f"Migration {migration_file} executed successfully")


if __name__ == "__main__":
    Database.initialize()
    with Database.get_cursor() as cursor:
        cursor.execute("SELECT version();")
        result = cursor.fetchone()
        print(f"PostgreSQL version: {result['version']}")
    Database.close()
