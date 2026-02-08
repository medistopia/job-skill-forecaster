"""
conftest.py — shared fixtures for pytest.
Adds project root to sys.path so imports work from tests/.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
