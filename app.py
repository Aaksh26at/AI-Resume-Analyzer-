"""
AI Resume Analyzer & Job-Description Matcher — Streamlit app.

Upload (or paste) a resume and a job description, and get:
  • an overall match score,
  • matched vs. missing skills,
  • the most important keywords from the job description.

Run:  streamlit run app.py
"""

import io
import os

import streamlit as st

from matcher import match

st.set_page_config(page_title="AI Resume Analyzer", page_icon="🧭", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))


def read_pdf(file) -> str:
    """Extract text from an uploaded PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover
        st.error("pypdf is not installed. Run: pip install -r requirements.txt")
        return ""
    reader = PdfReader(io.BytesIO(file.read()))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_sample(name: str) -> str:
    path = os.path.join(HERE, "sample_data", name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return ""


st.title("🧭 AI Resume Analyzer & Job-Description Matcher")
st.caption("See how well a resume fits a job — with a match score and a skill-gap report.")

use_sample = st.toggle("Load a sample resume + job description", value=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Resume")
    resume_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], key="resume")
    resume_default = load_sample("sample_resume.txt") if use_sample else ""
    resume_text = st.text_area("…or paste resume text", value=resume_default, height=260)
    if resume_file is not None:
        if resume_file.type == "application/pdf":
            resume_text = read_pdf(resume_file)
        else:
            resume_text = resume_file.read().decode("utf-8", errors="ignore")

with col2:
    st.subheader("💼 Job description")
    jd_default = load_sample("sample_jd.txt") if use_sample else ""
    jd_text = st.text_area("Paste the job description", value=jd_default, height=260)

st.divider()

if st.button("Analyze match", type="primary", use_container_width=True):
    if not resume_text.strip() or not jd_text.strip():
        st.warning("Please provide both a resume and a job description.")
        st.stop()

    result = match(resume_text, jd_text)

    m1, m2, m3 = st.columns(3)
    m1.metric("Overall match", f"{result.score:.0f}%")
    m2.metric("Skills matched", len(result.matched_skills))
    m3.metric("Skill gaps", len(result.missing_skills))

    st.progress(min(max(result.score / 100, 0.0), 1.0))
    if result.score >= 55:
        st.success("Strong alignment — this resume maps well to the role.")
    elif result.score >= 35:
        st.warning("Moderate alignment — worth tailoring the resume to close the gaps below.")
    else:
        st.error("Low alignment — significant tailoring recommended before applying.")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("✅ Skills you already match")
        if result.matched_skills:
            st.write(", ".join(sorted(result.matched_skills)))
        else:
            st.info("No overlapping skills detected from the vocabulary.")
    with g2:
        st.subheader("⚠️ Skills to add / highlight")
        if result.missing_skills:
            st.write(", ".join(sorted(result.missing_skills)))
        else:
            st.success("No obvious skill gaps — nice!")

    st.subheader("🔑 Top keywords in the job description")
    if result.top_keywords:
        st.write(
            " · ".join(f"**{kw}**" for kw, _ in result.top_keywords)
        )
    else:
        st.info("No keywords extracted.")

st.caption("Match score uses TF-IDF + cosine similarity; skill detection uses a curated tech vocabulary.")
