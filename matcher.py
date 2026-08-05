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


def tfidf_similarity(a: str, b: str) -> float:
    """Cosine similarity of two texts over their shared TF-IDF vocabulary.

    Split out of match() so evaluate.py can measure this signal on its own
    rather than only ever seeing it pre-blended.
    """
    a_clean, b_clean = clean_text(a), clean_text(b)
    if not a_clean or not b_clean:
        return 0.0
    vec = TfidfVectorizer(stop_words=_STOP, ngram_range=(1, 2))
    tfidf = vec.fit_transform([a_clean, b_clean])
    return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])


# Weight on cosine similarity; the remainder goes to skill coverage. Previously
# 0.4 by assumption.
#
# The honest result of measuring it (evaluate.py): the sweep is flat. NDCG@5 is
# 0.9460 for every alpha from 0.10 to 0.90, and 0.9541 at 1.00 — an 0.008 edge
# that comes from a single position on a single query out of six. Dropping
# coverage to chase that would overfit a hand-written benchmark and would gut
# the skill-gap report, which is the feature people actually use.
#
# So this stays a blend, set to the middle of the flat plateau. The measurement
# did not find a better weight; it found that this knob was never the problem.
# The real weakness is documented in the README: the matcher cannot tell depth
# from vocabulary, and ranks a junior backend resume above a senior one.
WEIGHT_COSINE = 0.5


def match(resume_text: str, jd_text: str) -> MatchResult:
    """Compute the overall match and skill breakdown."""
    if not clean_text(resume_text) or not clean_text(jd_text):
        return MatchResult(score=0.0)

    sim = tfidf_similarity(resume_text, jd_text)

    jd_skills = find_skills(jd_text)
    resume_skills = find_skills(resume_text)
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)

    # Blend of "does this read like the role" and "does it have the skills the
    # role asks for". The weight is measured, not chosen — see above.
    coverage = len(matched) / len(jd_skills) if jd_skills else sim
    score = round((WEIGHT_COSINE * sim + (1 - WEIGHT_COSINE) * coverage) * 100, 1)

    return MatchResult(
        score=score,
        matched_skills=matched,
        missing_skills=missing,
        top_keywords=top_keywords(jd_text),
    )
