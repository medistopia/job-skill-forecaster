"""
Skill extraction from job posting text.

Uses regex-based matching with a comprehensive skill taxonomy.
Matches against all skills tracked in the forecaster database.
"""
import re
from typing import Set, List
from dataclasses import dataclass


@dataclass
class SkillMatch:
    """Represents a matched skill with category info."""
    skill_name: str
    category: str
    confidence: float = 1.0


class SkillExtractor:
    """Extract technical skills from job descriptions using regex patterns."""

    SKILL_TAXONOMY = {
        "programming_languages": [
            "python", "java", "javascript", "typescript", "c++", "c#", "ruby",
            "go", "golang", "rust", "swift", "kotlin", "scala", "r", "php",
            "perl", "dart", "elixir", "haskell", "julia",
        ],
        "web_frontend": [
            "react", "vue", "vue.js", "angular", "svelte", "next.js",
            "html", "css", "tailwind", "bootstrap",
        ],
        "web_backend": [
            "node.js", "express", "fastapi", "flask", "django", "spring boot",
            "graphql", "rest api", "grpc",
        ],
        "databases": [
            "sql", "postgresql", "mysql", "mongodb", "redis", "cassandra",
            "dynamodb", "elasticsearch", "snowflake",
        ],
        "cloud_platforms": [
            "aws", "azure", "gcp", "google cloud",
        ],
        "devops_tools": [
            "docker", "kubernetes", "jenkins", "github actions",
            "terraform", "ansible", "ci/cd", "git", "linux",
        ],
        "ml_ai": [
            "machine learning", "deep learning", "tensorflow", "pytorch",
            "scikit-learn", "keras", "xgboost", "lightgbm",
            "hugging face", "transformers", "opencv", "spacy",
            "pandas", "numpy", "scipy",
            "llm", "langchain", "rag",
            "natural language processing", "computer vision", "data science",
        ],
        "data_tools": [
            "spark", "hadoop", "airflow", "kafka", "dbt",
            "databricks", "tableau", "power bi", "looker",
        ],
        "mlops": [
            "mlflow", "kubeflow", "wandb", "dvc",
        ],
        "methodologies": [
            "agile", "scrum", "devops", "microservices", "tdd",
        ],
    }

    def __init__(self):
        # Flatten taxonomy into (skill, category) pairs, longest first
        self._entries: List[tuple] = []
        for category, skills in self.SKILL_TAXONOMY.items():
            for skill in skills:
                self._entries.append((skill, category))
        self._entries.sort(key=lambda x: len(x[0]), reverse=True)

        # Compile regex patterns with word boundaries
        self._patterns = []
        for skill, category in self._entries:
            escaped = re.escape(skill)
            escaped = escaped.replace(r"\ ", r"\s+")
            pattern = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
            self._patterns.append((pattern, skill, category))

    def extract(self, text: str) -> List[SkillMatch]:
        """Extract skills with category info."""
        if not text:
            return []
        text_lower = text.lower()
        seen = set()
        matches = []
        for pattern, skill_name, category in self._patterns:
            if skill_name not in seen and pattern.search(text_lower):
                seen.add(skill_name)
                matches.append(SkillMatch(skill_name=skill_name, category=category))
        return matches

    def extract_skill_names(self, text: str) -> Set[str]:
        """Extract just skill name strings (used by pipeline and API)."""
        return {m.skill_name for m in self.extract(text)}


# Singleton
_extractor = None


def get_skill_extractor() -> SkillExtractor:
    global _extractor
    if _extractor is None:
        _extractor = SkillExtractor()
    return _extractor


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    sample = """
    Senior ML Engineer: Python, PyTorch, TensorFlow, AWS, Docker, Kubernetes.
    SQL (PostgreSQL), REST API, FastAPI. MLflow for experiment tracking.
    Experience with LLMs and LangChain preferred.
    """
    extractor = get_skill_extractor()
    skills = extractor.extract(sample)
    print("Extracted Skills:")
    for s in sorted(skills, key=lambda x: x.category):
        print(f"  {s.skill_name:25s} [{s.category}]")
    print(f"\nTotal: {len(skills)}")
