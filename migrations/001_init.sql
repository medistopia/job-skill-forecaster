-- 001_init.sql
-- Core schema for Job Skill Forecaster

CREATE TABLE IF NOT EXISTS job_postings (
  id BIGSERIAL PRIMARY KEY,
  source TEXT NOT NULL,
  url TEXT UNIQUE,
  title TEXT NOT NULL,
  company TEXT,
  location TEXT,
  posted_at TIMESTAMPTZ,
  scraped_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  description_text TEXT
);

CREATE TABLE IF NOT EXISTS skills (
  id BIGSERIAL PRIMARY KEY,
  skill_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS job_posting_skills (
  posting_id BIGINT NOT NULL REFERENCES job_postings(id) ON DELETE CASCADE,
  skill_id BIGINT NOT NULL REFERENCES skills(id) ON DELETE CASCADE,
  PRIMARY KEY (posting_id, skill_id)
);

CREATE TABLE IF NOT EXISTS skill_daily_counts (
  date DATE NOT NULL,
  skill_id BIGINT NOT NULL REFERENCES skills(id) ON DELETE CASCADE,
  count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (date, skill_id)
);

-- Helpful indexes
CREATE INDEX IF NOT EXISTS idx_job_postings_scraped_at ON job_postings(scraped_at);
CREATE INDEX IF NOT EXISTS idx_job_postings_posted_at ON job_postings(posted_at);
CREATE INDEX IF NOT EXISTS idx_job_postings_company ON job_postings(company);
