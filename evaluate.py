"""
Measure whether the match score actually ranks the better resume higher.

The matcher previously scored a resume against a job description as

    score = 0.4 * tfidf_cosine + 0.6 * skill_coverage

with no evaluation anywhere in the repo. Those weights were guessed. A score
with no ground truth behind it is a number, not a measurement — it cannot be
wrong, which is precisely the problem.

benchmark/corpus.json assigns every (job description, resume) pair a relevance
grade:

    3  written for this role
    2  right role, junior or partial
    1  adjacent role with genuine overlap
    0  unrelated

Ranking quality is scored with NDCG, which rewards putting grade-3 above
grade-2 above grade-1 rather than only checking the top hit.

A first version of this benchmark used one correct resume per JD and scored
100% at every weighting — it could not distinguish between scoring rules, so it
was not measuring anything. The partial and adjacent candidates exist to make
the task discriminating.

Usage:  python evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matcher import find_skills, tfidf_similarity

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "benchmark" / "corpus.json"
REPORT = ROOT / "benchmark" / "results.json"


def load() -> tuple[list[dict], dict[str, list[str]]]:
    raw = json.loads(CORPUS.read_text(encoding="utf-8"))
    return raw["roles"], raw["adjacent"]


def candidates(roles: list[dict]) -> list[tuple[str, str]]:
    """Every resume in the pool, as (candidate_id, text)."""
    pool = [(r["id"], r["resume"]) for r in roles]
    pool += [(f"{r['id']}__partial", r["partial"]) for r in roles]
    return pool


def grade(jd_id: str, cand_id: str, adjacent: dict[str, list[str]]) -> int:
    base = cand_id.replace("__partial", "")
    partial = cand_id.endswith("__partial")
    if base == jd_id:
        return 2 if partial else 3
    if base in adjacent.get(jd_id, []):
        return 1 if not partial else 0
    return 0


def ndcg(grades_in_rank_order: list[int], k: int) -> float:
    def dcg(gs: list[int]) -> float:
        return sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gs[:k]))
    ideal = sorted(grades_in_rank_order, reverse=True)
    best = dcg(ideal)
    return dcg(grades_in_rank_order) / best if best > 0 else 0.0


def components(resume: str, jd: str) -> tuple[float, float]:
    sim = tfidf_similarity(resume, jd)
    jd_skills = find_skills(jd)
    coverage = len(jd_skills & find_skills(resume)) / len(jd_skills) if jd_skills else 0.0
    return sim, coverage


def score_alpha(roles, adjacent, pool, table, alpha: float, k: int = 5):
    ndcgs, top1_correct = [], 0
    for role in roles:
        ranked = sorted(
            ((alpha * table[(role["id"], cid)][0]
              + (1 - alpha) * table[(role["id"], cid)][1], cid) for cid, _ in pool),
            reverse=True,
        )
        gs = [grade(role["id"], cid, adjacent) for _, cid in ranked]
        ndcgs.append(ndcg(gs, k))
        top1_correct += gs[0] == 3
    return float(np.mean(ndcgs)), top1_correct / len(roles)


def main() -> None:
    roles, adjacent = load()
    pool = candidates(roles)
    print(f"{len(roles)} job descriptions x {len(pool)} candidate resumes "
          f"= {len(roles) * len(pool)} judged pairs\n")

    table = {
        (role["id"], cid): components(text, role["jd"])
        for role in roles
        for cid, text in pool
    }

    print("single signals:")
    for label, a in (("tfidf cosine alone", 1.0), ("skill coverage alone", 0.0)):
        n, p = score_alpha(roles, adjacent, pool, table, a)
        print(f"  {label:<22} NDCG@5 {n:.4f}   top-1 exact {p:5.1%}")

    print("\nblend sweep (alpha = weight on cosine):")
    sweep = []
    for i in range(21):
        alpha = i / 20
        n, p = score_alpha(roles, adjacent, pool, table, alpha)
        sweep.append({"alpha": alpha, "ndcg_at_5": n, "top1_exact": p})
        note = "   <- shipped previously" if abs(alpha - 0.4) < 1e-9 else ""
        if i % 2 == 0 or note:
            print(f"  alpha {alpha:.2f}   NDCG@5 {n:.4f}   top-1 {p:5.1%}{note}")

    best = max(sweep, key=lambda r: r["ndcg_at_5"])
    tied = [r["alpha"] for r in sweep
            if abs(r["ndcg_at_5"] - best["ndcg_at_5"]) < 1e-9]
    chosen = tied[len(tied) // 2]
    previous = next(r for r in sweep if abs(r["alpha"] - 0.4) < 1e-9)

    print(f"\nbest NDCG@5 {best['ndcg_at_5']:.4f} at alpha "
          f"[{min(tied):.2f}, {max(tied):.2f}] — taking {chosen:.2f}")
    print(f"previously shipped alpha 0.40: NDCG@5 {previous['ndcg_at_5']:.4f}")
    delta = best["ndcg_at_5"] - previous["ndcg_at_5"]
    print(f"improvement from choosing the weight by measurement: {delta:+.4f}")

    print("\nper-role ranking at the chosen alpha (grades of the top 3):")
    for role in roles:
        ranked = sorted(
            ((chosen * table[(role["id"], cid)][0]
              + (1 - chosen) * table[(role["id"], cid)][1], cid) for cid, _ in pool),
            reverse=True,
        )
        gs = [grade(role["id"], cid, adjacent) for _, cid in ranked]
        flag = "ok  " if gs[0] == 3 else "MISS"
        print(f"  {flag} {role['id']:<18} grades {gs[:3]}   top: {ranked[0][1]}")

    REPORT.write_text(json.dumps({
        "task": "rank resumes by graded relevance for each job description",
        "grades": {"3": "written for role", "2": "right role, partial",
                   "1": "adjacent role", "0": "unrelated"},
        "n_judged_pairs": len(roles) * len(pool),
        "metric": "NDCG@5",
        "sweep": sweep,
        "previous_alpha": 0.4,
        "previous": previous,
        "chosen_alpha": chosen,
        "best": best,
        "caveat": (
            "Hand-written benchmark: six roles, twelve resumes, relevance "
            "grades assigned by the author. Enough to choose between scoring "
            "rules and to catch a badly behaved one. Nowhere near enough to "
            "claim general accuracy on real resumes, and the grades encode "
            "one person's judgement of what 'adjacent' means."
        ),
    }, indent=2))
    print(f"\nwrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
