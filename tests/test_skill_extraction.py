"""Tests for the skill extraction module."""
import pytest
from src.ingestion.skill_extraction import get_skill_extractor, SkillExtractor


@pytest.fixture
def extractor():
    return get_skill_extractor()


class TestSkillExtraction:
    """Unit tests for skill name extraction."""

    def test_returns_set(self, extractor):
        result = extractor.extract_skill_names("Python and Docker")
        assert isinstance(result, set)

    def test_empty_input(self, extractor):
        assert extractor.extract_skill_names("") == set()
        assert extractor.extract_skill_names(None) == set()

    def test_single_skill(self, extractor):
        result = extractor.extract_skill_names("Must know Python")
        assert "python" in result

    def test_multiple_skills(self, extractor):
        text = "We need Python, Docker, AWS, and PostgreSQL experience"
        result = extractor.extract_skill_names(text)
        assert {"python", "docker", "aws", "postgresql"}.issubset(result)

    def test_case_insensitive(self, extractor):
        result = extractor.extract_skill_names("PYTHON and DOCKER and AWS")
        assert {"python", "docker", "aws"}.issubset(result)

    def test_ml_skills(self, extractor):
        text = "Experience with PyTorch, TensorFlow, and scikit-learn required"
        result = extractor.extract_skill_names(text)
        assert {"pytorch", "tensorflow", "scikit-learn"}.issubset(result)

    def test_multi_word_skills(self, extractor):
        text = "Deep understanding of machine learning and natural language processing"
        result = extractor.extract_skill_names(text)
        assert "machine learning" in result

    def test_emerging_skills(self, extractor):
        text = "Build RAG pipelines with LangChain and LLM integration"
        result = extractor.extract_skill_names(text)
        assert {"rag", "langchain", "llm"}.issubset(result)

    def test_mlops_skills(self, extractor):
        text = "Track experiments with MLflow, deploy with Kubernetes"
        result = extractor.extract_skill_names(text)
        assert {"mlflow", "kubernetes"}.issubset(result)

    def test_no_false_positives_on_unrelated_text(self, extractor):
        text = "We are looking for a passionate team player with great communication"
        result = extractor.extract_skill_names(text)
        # Should not match random words as skills
        assert "great" not in result
        assert "team" not in result

    def test_dotted_skills(self, extractor):
        text = "Node.js and Vue.js experience preferred"
        result = extractor.extract_skill_names(text)
        assert "node.js" in result


class TestSkillCategories:
    """Tests for the category-aware extract() method."""

    def test_extract_returns_skill_match_objects(self, extractor):
        matches = extractor.extract("Python and Docker")
        assert len(matches) >= 2
        assert all(hasattr(m, "skill_name") for m in matches)
        assert all(hasattr(m, "category") for m in matches)

    def test_categories_assigned(self, extractor):
        matches = extractor.extract("Python, AWS, React, PostgreSQL")
        categories = {m.category for m in matches}
        assert "programming_languages" in categories
        assert "cloud_platforms" in categories

    def test_typical_job_posting(self, extractor):
        text = """
        Senior ML Engineer: Python, PyTorch, TensorFlow, AWS, Docker,
        Kubernetes. SQL (PostgreSQL), REST API, FastAPI. MLflow for
        experiment tracking. Experience with LLM and LangChain preferred.
        """
        result = extractor.extract_skill_names(text)
        expected = {"python", "pytorch", "tensorflow", "aws", "docker",
                    "kubernetes", "sql", "postgresql", "fastapi", "mlflow",
                    "llm", "langchain"}
        assert expected.issubset(result), f"Missing: {expected - result}"
