"""
API route handlers for skill trend forecasting.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd

from database import Database
from src.features.feature_builder import (
    load_skill_timeseries,
    build_features_for_skill,
    FEATURE_COLS,
)
from src.ingestion.skill_extraction import get_skill_extractor

router = APIRouter()

# ---------------------------------------------------------------------------
# Model loading (lazy singleton)
# ---------------------------------------------------------------------------
_model = None


def _get_model():
    global _model
    if _model is None:
        models_dir = PROJECT_ROOT / "models"
        model_files = sorted(models_dir.glob("baseline_*.joblib"))
        if not model_files:
            raise RuntimeError("No trained model found in models/. Run baseline_model.py first.")
        _model = joblib.load(model_files[-1])  # latest
    return _model


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class SkillTrend(BaseModel):
    skill_name: str
    current_count: int
    avg_7d: float
    avg_30d: float
    momentum: float
    predicted_trending: bool
    trend_probability: float


class SkillForecast(BaseModel):
    skill_name: str
    current_daily_avg: float
    momentum: float
    predicted_trending: bool
    trend_probability: float
    history_7d: list[dict]
    feature_snapshot: dict


class PredictRequest(BaseModel):
    description: str


class PredictResponse(BaseModel):
    skills_found: list[str]
    skill_trends: list[SkillTrend]


# ---------------------------------------------------------------------------
# Helper: build latest features for one skill
# ---------------------------------------------------------------------------
def _latest_features_for_skill(skill_name: str) -> Optional[dict]:
    """Get the most recent feature row for a skill."""
    raw = load_skill_timeseries()
    skill_df = raw[raw["skill_name"] == skill_name][["date", "count"]]
    if skill_df.empty:
        return None

    featured = build_features_for_skill(skill_df)
    featured = featured.dropna(subset=FEATURE_COLS)
    if featured.empty:
        return None

    latest = featured.iloc[-1]
    return latest.to_dict()


# ---------------------------------------------------------------------------
# GET /trends/current
# ---------------------------------------------------------------------------
@router.get("/trends/current", response_model=list[SkillTrend])
async def get_current_trends(
    limit: int = Query(default=20, ge=1, le=100),
    sort_by: str = Query(default="trend_probability", enum=["trend_probability", "momentum", "current_count"]),
):
    """
    Return the top trending skills right now, ranked by trend probability.
    """
    model = _get_model()
    raw = load_skill_timeseries()
    results = []

    for skill_name, group in raw.groupby("skill_name"):
        skill_df = group[["date", "count"]].copy()
        featured = build_features_for_skill(skill_df)
        featured = featured.dropna(subset=FEATURE_COLS)
        if featured.empty:
            continue

        latest = featured.iloc[-1]
        X = np.array([[latest[c] for c in FEATURE_COLS]])
        prob = float(model.predict_proba(X)[0][1])
        predicted = bool(model.predict(X)[0])

        results.append(SkillTrend(
            skill_name=skill_name,
            current_count=int(latest["count"]),
            avg_7d=round(float(latest.get("rolling_mean_7d", 0)), 2),
            avg_30d=round(float(latest.get("rolling_mean_30d", 0)), 2),
            momentum=round(float(latest.get("momentum_7d_30d", 0)), 4),
            predicted_trending=predicted,
            trend_probability=round(prob, 4),
        ))

    results.sort(key=lambda x: getattr(x, sort_by), reverse=True)
    return results[:limit]


# ---------------------------------------------------------------------------
# GET /trends/history
# ---------------------------------------------------------------------------
@router.get("/trends/history")
async def get_trend_history(
    skills: str = Query(description="Comma-separated skill names", examples=["python,pytorch,rust"]),
    days: int = Query(default=30, ge=7, le=90),
):
    """
    Return daily count history for selected skills (for charting).
    """
    skill_list = [s.strip().lower() for s in skills.split(",")]

    with Database.get_cursor() as cursor:
        cursor.execute(
            """
            SELECT sdc.date, s.skill_name, sdc.count
            FROM skill_daily_counts sdc
            JOIN skills s ON sdc.skill_id = s.id
            WHERE s.skill_name = ANY(%s)
              AND sdc.date >= CURRENT_DATE - %s * INTERVAL '1 day'
            ORDER BY sdc.date, s.skill_name
            """,
            (skill_list, days),
        )
        rows = cursor.fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail=f"No data found for skills: {skill_list}")

    # Group by skill
    history = {}
    for row in rows:
        name = row["skill_name"]
        if name not in history:
            history[name] = []
        history[name].append({
            "date": row["date"].isoformat(),
            "count": row["count"],
        })

    return {"skills": history, "days": days}


# ---------------------------------------------------------------------------
# GET /forecast/{skill}
# ---------------------------------------------------------------------------
@router.get("/forecast/{skill}", response_model=SkillForecast)
async def get_skill_forecast(skill: str):
    """
    Get a 7-day trend forecast for a specific skill.
    """
    skill = skill.lower().strip()
    model = _get_model()

    features = _latest_features_for_skill(skill)
    if features is None:
        raise HTTPException(status_code=404, detail=f"Skill '{skill}' not found or not enough data")

    X = np.array([[features[c] for c in FEATURE_COLS]])
    prob = float(model.predict_proba(X)[0][1])
    predicted = bool(model.predict(X)[0])

    # Get last 7 days of history
    with Database.get_cursor() as cursor:
        cursor.execute(
            """
            SELECT sdc.date, sdc.count
            FROM skill_daily_counts sdc
            JOIN skills s ON sdc.skill_id = s.id
            WHERE s.skill_name = %s
            ORDER BY sdc.date DESC
            LIMIT 7
            """,
            (skill,),
        )
        history = [{"date": r["date"].isoformat(), "count": r["count"]} for r in cursor.fetchall()]

    return SkillForecast(
        skill_name=skill,
        current_daily_avg=round(float(features.get("rolling_mean_7d", 0)), 2),
        momentum=round(float(features.get("momentum_7d_30d", 0)), 4),
        predicted_trending=predicted,
        trend_probability=round(prob, 4),
        history_7d=history,
        feature_snapshot={
            col: round(float(features[col]), 4) for col in FEATURE_COLS if col in features
        },
    )


# ---------------------------------------------------------------------------
# GET /skills
# ---------------------------------------------------------------------------
@router.get("/skills")
async def list_skills():
    """List all tracked skills with basic stats."""
    with Database.get_cursor() as cursor:
        cursor.execute(
            """
            SELECT s.skill_name,
                   COUNT(sdc.date) as days_tracked,
                   COALESCE(SUM(sdc.count), 0) as total_mentions,
                   COALESCE(ROUND(AVG(sdc.count)::numeric, 1), 0) as avg_daily
            FROM skills s
            LEFT JOIN skill_daily_counts sdc ON sdc.skill_id = s.id
            GROUP BY s.skill_name
            ORDER BY total_mentions DESC
            """
        )
        rows = cursor.fetchall()

    return {
        "total_skills": len(rows),
        "skills": [
            {
                "name": r["skill_name"],
                "days_tracked": r["days_tracked"],
                "total_mentions": int(r["total_mentions"]),
                "avg_daily": float(r["avg_daily"]),
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------
@router.post("/predict", response_model=PredictResponse)
async def predict_from_description(req: PredictRequest):
    """
    Analyze a job description: extract skills and show their trend status.
    """
    extractor = get_skill_extractor()
    found_skills = extractor.extract_skill_names(req.description)

    if not found_skills:
        return PredictResponse(skills_found=[], skill_trends=[])

    model = _get_model()
    trends = []

    for skill_name in sorted(found_skills):
        features = _latest_features_for_skill(skill_name)
        if features is None:
            continue

        X = np.array([[features[c] for c in FEATURE_COLS]])
        prob = float(model.predict_proba(X)[0][1])
        predicted = bool(model.predict(X)[0])

        trends.append(SkillTrend(
            skill_name=skill_name,
            current_count=int(features.get("count", 0)),
            avg_7d=round(float(features.get("rolling_mean_7d", 0)), 2),
            avg_30d=round(float(features.get("rolling_mean_30d", 0)), 2),
            momentum=round(float(features.get("momentum_7d_30d", 0)), 4),
            predicted_trending=predicted,
            trend_probability=round(prob, 4),
        ))

    trends.sort(key=lambda x: x.trend_probability, reverse=True)

    return PredictResponse(
        skills_found=sorted(found_skills),
        skill_trends=trends,
    )
