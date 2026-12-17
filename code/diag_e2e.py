"""Split the paired A/B gap by whether the primary-source page was inside the top-5.

Consumes results/e2e_pair.jsonl + a results/runs_*.jsonl ranking + the official queries
file (for qrels) and writes results/e2e_subset.json.

Usage:
    python code/diag_e2e.py --queries ledger/work/queries.jsonl \
        [--runs results/runs_colbert_cbce_2000.jsonl] [--out results/e2e_subset.json]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--e2e", default="results/e2e_pair.jsonl")
ap.add_argument("--runs", default="results/runs_colbert_cbce_2000.jsonl")
ap.add_argument("--queries", required=True)
ap.add_argument("--out", default="results/e2e_subset.json")
args = ap.parse_args()

qrels = {}
for l in open(args.queries, encoding="utf-8"):
    q = json.loads(l)
    qrels[q["query_id"]] = {g["doc_id"]: g["relevance"] for g in q["qrels"]}

rows = [json.loads(l) for l in open(args.e2e, encoding="utf-8")]
by = defaultdict(dict)
for r in rows:
    by[r["query_id"]][r["arm"]] = r
paired = {q: a for q, a in by.items() if "A" in a and "B" in a}

best = {}
for l in open(args.runs, encoding="utf-8"):
    r = json.loads(l)
    best[r["query_id"]] = r

hit2 = hit1 = 0
inside, outside = [], []
for q, arms in paired.items():
    rec = best.get(q)
    rel = qrels.get(q)
    if not rec or not rel:
        continue
    top5 = set(rec["rank"][:5])
    rel1 = {d for d, g in rel.items() if g >= 1}
    rel2 = {d for d, g in rel.items() if g == 2}
    has2 = bool(top5.intersection(rel2))
    has1 = bool(top5.intersection(rel1))
    hit2 += has2
    hit1 += has1
    (inside if has2 else outside).append((q, arms))

n = hit2 + len(outside)
print(f"n={n} | top-5 has a primary-source page (rel==2): {hit2} ({100 * hit2 / n:.0f}%) | "
      f"has any rel>=1 page: {hit1} ({100 * hit1 / n:.0f}%)")


def rate(sub, arm):
    if not sub:
        return float("nan"), 0
    return 100 * sum(1 for _, a in sub if a[arm]["ok1pct"]) / len(sub), len(sub)


out = {"n": n, "primary_in_top5": hit2, "any_rel1_in_top5": hit1, "subsets": {}}
print(f"\n{'subset':22s}{'n':>5s}{'A ±1%':>9s}{'B ±1%':>9s}{'A-B':>8s}")
for name, sub in (("primary_in_top5", inside), ("primary_missing", outside)):
    a, k = rate(sub, "A")
    b, _ = rate(sub, "B")
    print(f"{name:22s}{k:5d}{a:8.1f}%{b:8.1f}%{a - b:+8.1f}")
    out["subsets"][name] = {"n": k, "A": round(a, 1), "B": round(b, 1), "diff": round(a - b, 1)}

Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(f"wrote {args.out}")
