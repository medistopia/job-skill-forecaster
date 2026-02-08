"""Tests for the FastAPI endpoints (requires running API server + seeded DB)."""
import pytest
import requests

BASE_URL = "http://127.0.0.1:8000"


def api_available():
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not api_available(),
    reason="API server not running on localhost:8000"
)


class TestHealthEndpoint:

    def test_health_returns_200(self):
        r = requests.get(f"{BASE_URL}/health")
        assert r.status_code == 200

    def test_health_has_db_status(self):
        data = requests.get(f"{BASE_URL}/health").json()
        assert data["status"] == "ok"
        assert data["database"] == "connected"


class TestTrendsEndpoint:

    def test_trends_current_returns_list(self):
        r = requests.get(f"{BASE_URL}/trends/current?limit=5")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert len(data) <= 5

    def test_trends_current_has_required_fields(self):
        data = requests.get(f"{BASE_URL}/trends/current?limit=1").json()
        if data:
            item = data[0]
            assert "skill_name" in item
            assert "trend_probability" in item
            assert "momentum" in item
            assert "predicted_trending" in item

    def test_trends_sorted_by_probability(self):
        data = requests.get(f"{BASE_URL}/trends/current?limit=10").json()
        probs = [d["trend_probability"] for d in data]
        assert probs == sorted(probs, reverse=True)

    def test_trends_history(self):
        r = requests.get(f"{BASE_URL}/trends/history?skills=python,aws&days=14")
        assert r.status_code == 200
        data = r.json()
        assert "skills" in data
        assert "python" in data["skills"]


class TestForecastEndpoint:

    def test_forecast_existing_skill(self):
        r = requests.get(f"{BASE_URL}/forecast/python")
        assert r.status_code == 200
        data = r.json()
        assert data["skill_name"] == "python"
        assert "trend_probability" in data
        assert "history_7d" in data

    def test_forecast_nonexistent_skill(self):
        r = requests.get(f"{BASE_URL}/forecast/nonexistent_xyz")
        assert r.status_code == 404


class TestPredictEndpoint:

    def test_predict_extracts_skills(self):
        r = requests.post(f"{BASE_URL}/predict", json={
            "description": "Python, Docker, AWS, FastAPI experience required"
        })
        assert r.status_code == 200
        data = r.json()
        assert "python" in data["skills_found"]
        assert "docker" in data["skills_found"]
        assert "aws" in data["skills_found"]

    def test_predict_returns_trends(self):
        r = requests.post(f"{BASE_URL}/predict", json={
            "description": "ML engineer: Python, PyTorch, MLflow"
        })
        data = r.json()
        assert len(data["skill_trends"]) > 0
        assert all("trend_probability" in t for t in data["skill_trends"])

    def test_predict_empty_description(self):
        r = requests.post(f"{BASE_URL}/predict", json={"description": "nothing here"})
        assert r.status_code == 200
        data = r.json()
        assert data["skills_found"] == []


class TestSkillsEndpoint:

    def test_skills_list(self):
        r = requests.get(f"{BASE_URL}/skills")
        assert r.status_code == 200
        data = r.json()
        assert "total_skills" in data
        assert data["total_skills"] > 0
        assert len(data["skills"]) > 0

    def test_skills_have_stats(self):
        data = requests.get(f"{BASE_URL}/skills").json()
        skill = data["skills"][0]
        assert "name" in skill
        assert "avg_daily" in skill
        assert "total_mentions" in skill
