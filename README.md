# Job Skill Demand Forecaster

> End-to-end ML system that predicts which tech skills are trending in the job market

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PostgreSQL 16](https://img.shields.io/badge/postgresql-16-blue.svg)](https://www.postgresql.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)](https://fastapi.tiangolo.com/)

## What It Does

Scrapes job postings, extracts skills, tracks daily trends, and uses a trained ML model to predict which skills will trend upward over the next 7 days. Serves predictions through a REST API.

**Example output from `/trends/current`:**
```
UP  langchain       prob=0.898  momentum=1.050
UP  mlflow          prob=0.874  momentum=0.962
UP  rag             prob=0.851  momentum=1.471
    llm             prob=0.469  momentum=1.083
    javascript      prob=0.238  momentum=0.985
```

## Architecture

```
Job Scraper ──► PostgreSQL ──► Feature Engine ──► ML Model ──► FastAPI
(daily)         4 tables        lags, rolling     GBClassifier  /trends
                                means, momentum   83% accuracy  /forecast
                                                  0.79 AUC      /predict
```

**Data flow:** Raw job postings → skill extraction (100+ skills, regex) → daily aggregation → time-series features (13 features including momentum, rolling stats, lags) → gradient boosting classifier → trend predictions via API.

**Key design decisions:**
- Temporal train/test split (no data leakage from the future)
- Momentum (7d vs 30d ratio) is the #1 predictive feature
- Walk-forward cross-validation across 4 folds
- Model falls back gracefully (XGBoost → sklearn GradientBoosting)

## Quick Start

```powershell
# Prerequisites: Python 3.12, Docker Desktop

# 1. Clone and setup
git clone https://github.com/medistopia/job-skill-forecaster.git
cd job-skill-forecaster
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.base.txt

# 3. Start database
docker compose up -d postgres

# 4. Initialize schema
python setup.py

# 5. Seed historical data (90 days of realistic trends)
python scripts/seed_historical_data.py

# 6. Train model
python src/models/baseline_model.py

# 7. Start API
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 8. Open interactive docs
# http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | DB connection check |
| GET | `/trends/current?limit=10` | Top trending skills ranked by ML probability |
| GET | `/trends/history?skills=python,rust&days=30` | Daily counts for charting |
| GET | `/forecast/{skill}` | 7-day forecast for a specific skill |
| GET | `/skills` | All tracked skills with stats |
| POST | `/predict` | Paste a job description → extract skills + trend status |

### Example: Analyze a job description

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"description": "ML engineer with Python, PyTorch, Docker, AWS, Kubernetes, MLflow"}'
```

Response:
```json
{
  "skills_found": ["aws", "docker", "kubernetes", "mlflow", "python", "pytorch"],
  "skill_trends": [
    {"skill_name": "mlflow", "predicted_trending": true, "trend_probability": 0.874},
    {"skill_name": "kubernetes", "predicted_trending": false, "trend_probability": 0.075}
  ]
}
```

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 83.5% |
| ROC AUC | 0.79 |
| F1 (trending class) | 0.36 |
| CV Avg Accuracy (4-fold) | 80.5% ± 3.5% |

**Top features by importance:**
1. `momentum_7d_30d` (0.254) — short vs long-term trend ratio
2. `rolling_std_14d` (0.153) — 2-week volatility
3. `rolling_std_7d` (0.137) — 1-week volatility
4. `rolling_mean_14d` (0.079)
5. `rolling_mean_7d` (0.076)

## Database Schema

```sql
job_postings       -- raw scraped data (source, url, title, company, description)
skills             -- normalized skill names (unique)
job_posting_skills -- many-to-many junction table
skill_daily_counts -- aggregated time series (date, skill_id, count)
```

## Project Structure

```
job-skill-forecaster/
├── database.py                 # Connection pool (psycopg v3)
├── setup.py                    # DB initialization
├── docker-compose.yml          # Postgres + API containers
├── Dockerfile                  # API image
├── migrations/                 # SQL schema (001, 002, 003)
├── models/                     # Saved .joblib models + metrics JSON
├── scripts/
│   └── seed_historical_data.py # Generate 90 days of realistic data
├── src/
│   ├── api/
│   │   ├── main.py             # FastAPI app + startup/shutdown
│   │   └── routes.py           # All endpoint handlers
│   ├── features/
│   │   └── feature_builder.py  # Lag, rolling, momentum features
│   ├── ingestion/
│   │   ├── pipeline.py         # Ingest + deduplicate postings
│   │   ├── skill_extraction.py # Regex-based extractor (100+ skills)
│   │   ├── daily_aggregation.py# Aggregate counts per day
│   │   └── scraper_adapter.py  # Bridge to existing scraper
│   └── models/
│       └── baseline_model.py   # Train, evaluate, save, MLflow log
├── tests/                      # Unit tests (pytest)
├── test_pipeline.py            # Integration test (DB → ingest → aggregate)
├── test_api.py                 # API endpoint smoke test
└── requirements.txt
```

## Tech Stack

- **ML:** scikit-learn GradientBoosting (XGBoost optional), pandas, numpy
- **API:** FastAPI, uvicorn, pydantic
- **Database:** PostgreSQL 16, psycopg v3 with connection pooling
- **Infra:** Docker Compose, MLflow (optional)
- **Testing:** pytest

## Running Tests

```powershell
# Pipeline integration test
python test_pipeline.py

# API endpoint test (start API first)
python test_api.py

# Unit tests
python -m pytest tests/ -v
```

## Future Work

- Connect live scraper (RemoteOK, Remotive APIs) for real daily data
- React dashboard with trend charts
- A/B testing framework for model versions
- Salary prediction model
- Automated retraining pipeline

## Contact

**Joshua Venegas**
- GitHub: [medistopia](https://github.com/medistopia)
- LinkedIn: [jevene](https://linkedin.com/in/jevene)
