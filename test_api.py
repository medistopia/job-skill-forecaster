"""Test all API endpoints."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import requests
import json

BASE = "http://127.0.0.1:8000"


def test_health():
    print("=== GET /health ===")
    r = requests.get(f"{BASE}/health")
    print(f"Status: {r.status_code}")
    print(f"Response: {r.json()}")
    print()


def test_trends():
    print("=== GET /trends/current (top 10) ===")
    r = requests.get(f"{BASE}/trends/current?limit=10")
    print(f"Status: {r.status_code}")
    for s in r.json():
        arrow = "UP" if s["predicted_trending"] else "  "
        print(f"  {arrow} {s['skill_name']:20s} prob={s['trend_probability']:.3f}  momentum={s['momentum']:.3f}  avg7d={s['avg_7d']}")
    print()


def test_forecast():
    print("=== GET /forecast/pytorch ===")
    r = requests.get(f"{BASE}/forecast/pytorch")
    print(f"Status: {r.status_code}")
    d = r.json()
    print(f"  Skill: {d['skill_name']}")
    print(f"  Trending: {d['predicted_trending']}  prob={d['trend_probability']}")
    print(f"  Momentum: {d['momentum']}")
    print(f"  Avg 7d: {d['current_daily_avg']}")
    print(f"  History: {len(d['history_7d'])} days")
    print()

    print("=== GET /forecast/rust ===")
    r = requests.get(f"{BASE}/forecast/rust")
    d = r.json()
    print(f"  Skill: {d['skill_name']}  trending={d['predicted_trending']}  prob={d['trend_probability']}")
    print()


def test_predict():
    print("=== POST /predict ===")
    desc = (
        "Looking for ML engineer with Python, PyTorch, Docker, and AWS experience. "
        "Kubernetes and MLflow knowledge a plus. SQL and FastAPI required."
    )
    r = requests.post(f"{BASE}/predict", json={"description": desc})
    print(f"Status: {r.status_code}")
    d = r.json()
    print(f"  Skills found: {d['skills_found']}")
    for t in d["skill_trends"]:
        arrow = "UP" if t["predicted_trending"] else "  "
        print(f"  {arrow} {t['skill_name']:20s} prob={t['trend_probability']:.3f}")
    print()


def test_skills():
    print("=== GET /skills ===")
    r = requests.get(f"{BASE}/skills")
    d = r.json()
    print(f"  Total skills tracked: {d['total_skills']}")
    for s in d["skills"][:5]:
        print(f"  {s['name']:20s} avg_daily={s['avg_daily']}  total={s['total_mentions']}")
    print()


def test_history():
    print("=== GET /trends/history ===")
    r = requests.get(f"{BASE}/trends/history?skills=python,pytorch,rust&days=14")
    print(f"Status: {r.status_code}")
    d = r.json()
    for skill, data in d["skills"].items():
        print(f"  {skill}: {len(data)} days of data")
    print()


if __name__ == "__main__":
    test_health()
    test_trends()
    test_forecast()
    test_predict()
    test_skills()
    test_history()
    print("All endpoint tests complete!")
