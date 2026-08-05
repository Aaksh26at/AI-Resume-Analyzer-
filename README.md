# AI Resume Analyzer & Job-Description Matcher

Scores how well a resume fits a job description, and reports which of the role's
skills the resume covers and which it misses.

Python, scikit-learn (TF-IDF + cosine similarity), Streamlit.

## The interesting part: it is now measured

The scoring rule used to be

```python
score = 0.4 * tfidf_cosine + 0.6 * skill_coverage
```

with **no evaluation anywhere in the repo**. Those two weights were guessed. A
score with no ground truth behind it cannot be wrong, which is exactly what is
wrong with it — there was no way to tell whether the matcher was good, bad, or
returning noise.

[`benchmark/corpus.json`](benchmark/corpus.json) now assigns every
(job description, resume) pair a relevance grade:

| grade | meaning |
|---|---|
| 3 | resume written for this role |
| 2 | right role, junior or partial |
| 1 | adjacent role with genuine overlap |
| 0 | unrelated |

Six job descriptions × twelve candidate resumes = 72 judged pairs, scored with
NDCG@5. Run `python evaluate.py`.

## What the measurement actually found

**The weight does not matter.** NDCG@5 is 0.9460 for every alpha from 0.10 to
0.90. Cosine alone (alpha 1.0) reaches 0.9541 — an 0.008 edge that traces to a
single position on a single query out of six. Chasing it would mean overfitting
a hand-written benchmark and deleting the coverage signal that the skill-gap
report depends on, so the blend stays, set to the middle of the flat plateau.

The honest summary is that tuning this knob was never going to help.

**The real weakness is that it cannot tell depth from vocabulary.** For the
backend engineer role it ranks the *junior* resume above the senior one:

```
MISS backend_engineer   grades [2, 3, 0]   top: backend_engineer__partial
```

The junior resume says Flask, Python, REST API, Docker, Git — all matching the
job description's literal wording. The senior one says FastAPI, PostgreSQL,
Kubernetes, GitLab CI/CD, twelve thousand requests per minute, two years
on-call. A bag-of-words model has no way to know the second is stronger; it only
sees fewer exact term overlaps.

That is a property of TF-IDF, not a bug to patch. Fixing it needs semantic
embeddings and some notion of seniority — see below.

## A first benchmark that measured nothing

The first version of the benchmark had one correct resume per job description
and scored **100% precision@1 at every single weighting**. It looked like a
pass. It was useless: an evaluation that cannot separate the options it is meant
to choose between is not an evaluation.

The partial and adjacent candidates exist to make the task discriminating. This
is kept in the repo history deliberately — building a benchmark that is too easy
is the most common way to convince yourself a model works.

## What it does

- Accepts a resume (PDF or text) and a pasted job description.
- Computes a match score blending TF-IDF cosine similarity with skill coverage.
- Reports matched vs. missing skills against a curated technical vocabulary.
- Extracts the highest-weighted keywords from the job description.

## Setup & run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt

streamlit run app.py            # the interface
python evaluate.py              # the benchmark
```

## Limitations

- **The benchmark is hand-written** — six roles, twelve resumes, grades assigned
  by one person. Enough to choose between scoring rules and to catch one that
  behaves badly. Not enough to claim general accuracy on real resumes, and the
  "adjacent role" grades encode a personal judgement.
- **The skills list is a fixed vocabulary.** Anything not in `SKILLS` is
  invisible, so the coverage signal quietly under-reports unusual stacks.
- **No semantic matching.** "Built REST APIs" and "developed web services" score
  as unrelated.
- **No sense of seniority, recency or duration.** Three years of Kubernetes and
  one week of Kubernetes look identical.

## Where this goes next

The measurement points at one specific fix rather than general polish: replace
TF-IDF with sentence-transformer embeddings and re-run the same benchmark. If
the backend case flips to `[3, 2, 0]`, the change earned its keep. If it does
not, it did not — which is the point of having a benchmark at all.
