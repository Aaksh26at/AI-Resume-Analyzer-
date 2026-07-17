"""
AI Resume Analyzer — core NLP matching logic.

Given a resume and a job description (plain text), this module:
  • computes an overall match score via TF-IDF + cosine similarity,
  • extracts the most important keywords from the job description,
  • reports which known skills are present vs. missing in the resume.

No external model downloads required — uses scikit-learn's TF-IDF.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# A curated vocabulary of technical skills for gap analysis. Multi-word skills
# are matched as phrases; single tokens as words. Extend freely.
SKILLS: list[str] = [
    "python", "sql", "r", "java", "c++", "scala", "excel", "google sheets",
    "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow", "pytorch", "keras",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "predictive modeling", "predictive modelling", "regression",
    "classification", "clustering", "feature engineering", "eda",
    "exploratory data analysis", "statistics", "statistical analysis", "a/b testing",
    "hypothesis testing", "time series", "recommendation systems",
    "power bi", "tableau", "looker", "matplotlib", "seaborn", "plotly", "streamlit",
    "dashboard", "data visualization", "data visualisation", "kpi", "reporting",
    "business intelligence", "etl", "data pipeline", "data engineering",
    "data warehousing", "airflow", "spark", "hadoop", "kafka",
    "mysql", "postgresql", "mongodb", "sqlite", "snowflake", "bigquery",
    "flask", "fastapi", "django", "rest api", "api", "microservices",
    "aws", "ec2", "s3", "rds", "azure", "gcp", "docker", "kubernetes",
    "git", "github", "gitlab", "ci/cd", "linux", "jupyter", "vs code",
    "mlops", "model deployment", "model evaluation", "cross-validation",
    "big data", "web scraping", "beautifulsoup", "selenium",
]

_STOP = "english"


@dataclass
class MatchResult:
    score: float                       # 0–100 overall match
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    top_keywords: list[tuple[str, float]] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Lowercase and collapse whitespace; keep +/# for c++/c#."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _contains_skill(text: str, skill: str) -> bool:
    """Word-boundary aware presence check (handles multi-word skills)."""
    pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def find_skills(text: str) -> set[str]:
    text = clean_text(text)
    return {s for s in SKILLS if _contains_skill(text, s)}


def top_keywords(jd_text: str, n: int = 12) -> list[tuple[str, float]]:
    """Highest TF-IDF terms in the job description (uni- and bi-grams)."""
    cleaned = clean_text(jd_text)
    if not cleaned:
        return []
    vec = TfidfVectorizer(stop_words=_STOP, ngram_range=(1, 2), max_features=2000)
    try:
        tfidf = vec.fit_transform([cleaned])
    except ValueError:
        return []
    scores = tfidf.toarray()[0]
    names = vec.get_feature_names_out()
    ranked = sorted(zip(names, scores), key=lambda x: x[1], reverse=True)
    # Filter out pure numbers / very short tokens.
    ranked = [(t, float(s)) for t, s in ranked if len(t) > 2 and not t.isdigit()]
    return ranked[:n]


def match(resume_text: str, jd_text: str) -> MatchResult:
    """Compute the overall match and skill breakdown."""
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    if not resume_clean or not jd_clean:
        return MatchResult(score=0.0)

    # Text similarity via shared-vocabulary TF-IDF + cosine.
    vec = TfidfVectorizer(stop_words=_STOP, ngram_range=(1, 2))
    tfidf = vec.fit_transform([resume_clean, jd_clean])
    sim = float(cosine_similarity(tfidf[0], tfidf[1])[0][0])

    jd_skills = find_skills(jd_text)
    resume_skills = find_skills(resume_text)
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)

    # Overall score blends text similarity with how many of the role's required
    # skills the resume actually covers — the latter is the stronger fit signal.
    coverage = len(matched) / len(jd_skills) if jd_skills else sim
    score = round((0.4 * sim + 0.6 * coverage) * 100, 1)

    return MatchResult(
        score=score,
        matched_skills=matched,
        missing_skills=missing,
        top_keywords=top_keywords(jd_text),
    )
