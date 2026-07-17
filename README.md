# AI Resume Analyzer & Job-Description Matcher

An NLP application that measures how well a **resume** fits a **job description** — returning an overall match score, the skills you already match, the skills you're missing, and the most important keywords from the job post.

Built with Python, Scikit-learn (TF-IDF + cosine similarity) and Streamlit.

---

## What it does

- Accepts a resume (PDF or text) and a pasted job description.
- Cleans and tokenises both documents.
- Computes an **overall match score** using **TF-IDF vectors + cosine similarity**.
- Detects skills from a curated technical vocabulary → reports **matched vs. missing** skills.
- Extracts the **top keywords** from the job description (uni- and bi-grams by TF-IDF weight).

## Tech stack

`Python` · `Scikit-learn` · `TF-IDF` · `Cosine similarity` · `pypdf` · `Streamlit`

## Project structure

```text
ai-resume-analyzer/
├── matcher.py               # core NLP logic (scoring, skills, keywords)
├── app.py                   # Streamlit interface
├── sample_data/             # sample resume + job description
├── requirements.txt
└── README.md
```

## Setup & run

```bash
# 1. create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. launch the app
streamlit run app.py
```

The app loads a sample resume + job description by default, so you can try it immediately.

## How the matching works

1. **Preprocessing** — lowercase, strip noise, collapse whitespace (keeps tokens like `c++`).
2. **Overall score** — both documents are TF-IDF vectorised (uni- + bi-grams, English stop-words removed); their **cosine similarity** becomes a 0–100 match score.
3. **Skill gap** — a curated skills vocabulary is matched (word-boundary aware) against both texts; the difference is the gap to close.
4. **Keywords** — the highest TF-IDF terms in the job description highlight what to emphasise.

## Possible extensions

- Swap TF-IDF for sentence-transformer embeddings for semantic matching.
- Section-aware parsing (experience vs. skills vs. education).
- Batch mode: rank one resume against many job descriptions.
