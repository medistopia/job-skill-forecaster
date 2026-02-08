"""
Job Skill Forecaster API

Endpoints:
  GET  /                    - Dashboard UI
  GET  /health              - Health check
  GET  /trends/current      - Top trending skills right now
  GET  /trends/history      - Historical trend data for charting
  GET  /forecast/{skill}    - 7-day outlook for a specific skill
  GET  /skills              - List all tracked skills
  POST /predict             - Analyze a job description for skills + trends
"""
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

from src.api.routes import router
from database import Database

app = FastAPI(
    title="Job Skill Forecaster API",
    description="Predict which tech skills are trending in the job market",
    version="0.1.0",
)

# CORS for frontend dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.on_event("startup")
async def startup():
    Database.initialize()


@app.on_event("shutdown")
async def shutdown():
    Database.close()


@app.get("/", include_in_schema=False)
async def dashboard():
    """Serve the dashboard UI."""
    dashboard_path = PROJECT_ROOT / "static" / "dashboard.html"
    if dashboard_path.exists():
        return FileResponse(dashboard_path)
    return {"message": "Dashboard not found. Place dashboard.html in static/"}


@app.get("/health")
async def health():
    """Health check endpoint."""
    try:
        with Database.get_cursor() as cursor:
            cursor.execute("SELECT 1")
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {e}"

    return {
        "status": "ok",
        "database": db_status,
        "timestamp": datetime.now().isoformat(),
    }
