#!/usr/bin/env python3
"""Stdlib-only check: every number quoted in README.md / RESULTS.md against results/.

Usage:
  python verify_results.py [--queries ledger/work/queries.jsonl] [--pages ledger/work/pages.jsonl]

Without arguments (what CI runs) it checks everything that depends only on shipped files:
  - README / RESULTS retrieval tables against results/metrics.json (both thresholds)
  - the paper baseline table against metrics.json["paper"]
  - end-to-end rates, paired counts and error buckets recomputed from e2e_pair.jsonl
  - the candidate ceiling against results/candidate_recall.json
  - the top-5 subset split against results/e2e_subset.json
  - the shape of results/full10k_dense512_noce.jsonl (10,000 rows, qrels stripped)

With --queries (official labels) it additionally recomputes:
  - the top-5 subset split from runs_colbert_cbce_2000.jsonl
  - subset-vs-full numbers (15.37/15.39, 22.17/22.42) from full10k_dense512_noce.jsonl
  - query counts and medians (10,000 rows; judged median 8; rel>=1 median 4; rel==2 median 2)
With --pages it additionally checks report-size statistics (494 reports, 47,820 pages,
mean 96.8, median 100).
"""
import argparse
import collections
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = (ROOT / "RESULTS.md").read_text(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--queries", default=None)
ap.add_argument("--pages", default=None)
args = ap.parse_args()

passed = 0
failed = []


def chk(cond, label):
    global passed
    if cond:
        passed += 1
    else:
        failed.append(label)


M = json.loads((R / "metrics.json").read_text(encoding="utf-8"))

ARM_LABELS = {
    "Fusion, no CE": "fusion_no_ce",
    "+ CE base (untrained)": "base_ce_30",
    "+ CE base (untrained, cand 30)": "base_ce_30",
    "+ CE fine-tuned (cand 30)": "tuned_ce_30",
    "+ CE fine-tuned (cand 80)": "tuned_ce_80",
    "ColBERT only": "colbert",
    "ColBERT → CE(30)": "colbert_ce30",
    "ColBERT → CE fine-tuned (30)": "colbert_ce30",
}
KEYS7 = ["R@1", "R@3", "R@5", "MRR", "nDCG@5", "nDCG@10", "hit@5"]
KEYS6 = ["R@1", "R@3", "R@5", "MRR", "nDCG@5", "hit@5"]
PAPER_LABELS = {"Paper BM25": "BM25", "Paper SPLADE": "SPLADE", "Paper ColBERT": "ColBERT"}


def cells(line):
    return [c.strip().replace("**", "").replace("\\*", "").strip()
            for c in line.strip().strip("|").split("|")]


def check_tables(doc, text, default_thr):
    thr = default_thr
    n_rows = n_cells = 0
    for line in text.splitlines():
        if line.startswith("## "):
            if "rel≥1" in line:
                thr = "rel>=1"
            elif "rel==2" in line:
                thr = "rel>=2"
            else:
                thr = default_thr
            continue
        if not line.startswith("|"):
            continue
        cs = cells(line)
        if not cs:
            continue
        label = cs[0]
        if label in PAPER_LABELS and doc == "RESULTS" and len(cs) >= 7:
            key = PAPER_LABELS[label]
            vals = M["paper"][key]
            for i, k in enumerate(KEYS7[:6]):
                try:
                    got = float(cs[1 + i])
                except ValueError:
                    continue
                n_cells += 1
                chk(abs(got - vals[i]) <= 0.05, f"{doc} paper {label} {k}: {got} vs {vals[i]}")
            n_rows += 1
            continue
        if label not in ARM_LABELS:
            continue
        key = ARM_LABELS[label]
        keys = KEYS7 if len(cs) >= 8 else KEYS6
        n_rows += 1
        for k, v in zip(keys, cs[1:1 + len(keys)]):
            try:
                got = float(v)
            except ValueError:
                continue
            exp = round(M["thresholds"][thr][key][k], 2)
            n_cells += 1
            chk(abs(got - exp) <= 0.005, f"{doc} {thr} {key} {k}: doc {got} vs metrics {exp}")
    chk(n_rows >= 6, f"{doc} table rows parsed ({n_rows})")
    return n_rows, n_cells


rows_readme, cells_readme = check_tables("README", README, "rel>=2")
rows_results, cells_results = check_tables("RESULTS", RESULTS, "rel>=2")
chk(rows_readme >= 6 and rows_results >= 12, "README/RESULTS arm tables parsed")

# ---------------- end-to-end numbers from e2e_pair.jsonl ----------------
e2e = [json.loads(l) for l in (R / "e2e_pair.jsonl").open(encoding="utf-8")]
by = collections.defaultdict(dict)
for r in e2e:
    by[r["query_id"]][r["arm"]] = r
paired = {q: a for q, a in by.items() if "A" in a and "B" in a}
n = len(paired)
chk(n == 100, f"paired questions == 100 (got {n})")


def rate(arm, fn):
    return 100 * sum(1 for a in paired.values() if fn(a[arm])) / n


A1, B1 = rate("A", lambda r: r["ok1pct"]), rate("B", lambda r: r["ok1pct"])
A5, B5 = rate("A", lambda r: r["ok005pct"]), rate("B", lambda r: r["ok005pct"])
chk(round(A1, 1) == 90.0 and f"{A1:.1f}%" in RESULTS and f"{A1:.1f}%" in README, "A ±1% 90.0%")
chk(round(B1, 1) == 71.0 and f"{B1:.1f}%" in RESULTS and f"{B1:.1f}%" in README, "B ±1% 71.0%")
chk(round(A5, 1) == 83.0 and f"{A5:.1f}%" in RESULTS, "A ±0.05% 83.0%")
chk(round(B5, 1) == 61.0 and f"{B5:.1f}%" in RESULTS, "B ±0.05% 61.0%")
chk(abs((A1 - B1) - 19.0) < 1e-9 and f"+{(A1 - B1):.1f}" in RESULTS, "A-B ±1% = +19.0")
chk(abs((A5 - B5) - 22.0) < 1e-9 and f"+{(A5 - B5):.1f}" in RESULTS, "A-B ±0.05% = +22.0")
chk(all(a["A"]["pred"] is not None and a["B"]["pred"] is not None for a in paired.values()),
    "answered 100% in both arms")

tab = collections.Counter((bool(a["A"]["ok1pct"]), bool(a["B"]["ok1pct"])) for a in paired.values())
line = (f"Paired outcome (±1%): both right {tab[(True, True)]} | "
        f"**A right / B wrong {tab[(True, False)]}** | A wrong / B right {tab[(False, True)]} | "
        f"both wrong {tab[(False, False)]}.")
chk(line in RESULTS, "paired outcome counts line in RESULTS")


def bucket(e):
    if e is None:
        return "none"
    if e <= 0.0005:
        return "le005"
    if e <= 0.01:
        return "05_1"
    if e <= 0.1:
        return "1_10"
    if e <= 10:
        return "10_1000"
    return "ge10x"


bA = collections.Counter(bucket(a["A"]["rel_err"]) for a in paired.values())
bB = collections.Counter(bucket(a["B"]["rel_err"]) for a in paired.values())
missA = n - round(A1 / 100 * n)
missB = n - round(B1 / 100 * n)
chk(bA["10_1000"] == 7 and bB["10_1000"] == 23, "10%-10x bucket counts 7 / 23")
chk(missA == 10 and missB == 29, "miss counts 10 / 29")
chk(f"**{bB['10_1000']} of 100**" in RESULTS and f"**{bA['10_1000']} of 100**" in RESULTS,
    "bucket counts quoted in RESULTS")
shA, shB = round(100 * bA["10_1000"] / missA), round(100 * bB["10_1000"] / missB)
chk(f"{shB:.0f}% vs {shA:.0f}%" in RESULTS and f"{shB:.0f}% vs {shA:.0f}%" in README,
    f"bucket share of misses {shA}% / {shB}%")
chk(f"{missB - missA} more misses overall ({missA} → {missB}), "
    f"{bB['10_1000'] - bA['10_1000']} more in this bucket ({bA['10_1000']} → {bB['10_1000']})." in RESULTS,
    "miss/bucket delta sentence")
chk(f"7/100 to 23/100 ({shB:.0f}% vs {shA:.0f}% of each arm's misses)" in README, "README error-shape sentence")

# ---------------- subset split (results/e2e_subset.json) ----------------
sub = json.loads((R / "e2e_subset.json").read_text(encoding="utf-8"))
ins, outs = sub["subsets"]["primary_in_top5"], sub["subsets"]["primary_missing"]
chk(ins["n"] == sub["primary_in_top5"] and outs["n"] == sub["n"] - sub["primary_in_top5"], "subset sizes sum to n")
chk(ins["n"] + outs["n"] == n, "subset n == paired n")
chk(f"| Primary page in top-5 | {ins['n']} | {ins['A']:.1f}% | {ins['B']:.1f}% | +{ins['diff']:.1f} |" in RESULTS,
    "RESULTS inside-top5 row matches e2e_subset.json")
chk(f"| Primary page missing | {outs['n']} | {outs['A']:.1f}% | {outs['B']:.1f}% | +{outs['diff']:.1f} |" in RESULTS,
    "RESULTS missing row matches e2e_subset.json")
chk(f"{ins['diff']:.1f}pp" in README and f"{outs['diff']:.1f}pp" in README,
    "README quotes subset gaps 10.2pp / 27.5pp")

# ---------------- candidate ceiling ----------------
cr = json.loads((R / "candidate_recall.json").read_text(encoding="utf-8"))
for thr, label, keys in (("rel>=1", "full", ("30", "80", "120")),
                         ("rel==2", "full", ("30", "80", "120")),
                         ("rel>=1", "prefix_1500", ("30", "80", "120"))):
    rk = cr["thresholds"][thr][label]["recall@k"]
    for k in keys:
        chk(f"{rk[k]:.2f}%" in RESULTS, f"candidate ceiling {thr} {label} k={k} = {rk[k]:.2f}% in RESULTS")
chk(cr["thresholds"]["rel>=1"]["full"]["n"] == 2000, "candidate ceiling n=2000")

# ---------------- full10k rankings (shape; numbers need --queries) ----------------
full = R / "full10k_dense512_noce.jsonl"
if full.exists():
    fn_rows = 0
    bad_keys = 0
    with full.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            fn_rows += 1
            if set(r) != {"query_id", "report", "rank", "n_pages"}:
                bad_keys += 1
    chk(fn_rows == 10000, f"full10k rows == 10000 (got {fn_rows})")
    chk(bad_keys == 0, "full10k rows have no qrels field")
else:
    chk(False, "results/full10k_dense512_noce.jsonl exists")

# ---------------- qrels-dependent checks ----------------
if args.queries:
    Q, order = {}, []
    for l in open(args.queries, encoding="utf-8"):
        q = json.loads(l)
        order.append(q["query_id"])
        Q[q["query_id"]] = {g["doc_id"]: g["relevance"] for g in q["qrels"]}
    chk(len(Q) == 10000, f"queries file rows == 10000 (got {len(Q)})")
    nj = [len(v) for v in Q.values()]
    chk(statistics.median(nj) == 8, f"median judged pages == 8 (got {statistics.median(nj)})")
    r1m = statistics.median([sum(1 for g in v.values() if g >= 1) for v in Q.values()])
    r2m = statistics.median([sum(1 for g in v.values() if g == 2) for v in Q.values()])
    chk(r1m == 4 and r2m == 2, f"rel>=1 median {r1m} == 4, rel==2 median {r2m} == 2")
    chk("median 8 judged pages" in RESULTS and "(median 100)" in RESULTS,
        "median 8 judged pages / median 100 quoted")

    # top-5 subset split recomputed from rankings + qrels
    runs = {}
    for l in (R / "runs_colbert_cbce_2000.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        runs[r["query_id"]] = set(r["rank"][:5])
    h2 = 0
    ins_rows, outs_rows = [], []
    for q, arms in paired.items():
        rel = Q.get(q)
        if rel is None or q not in runs:
            continue
        has2 = bool(runs[q].intersection({d for d, g in rel.items() if g == 2}))
        h2 += has2
        (ins_rows if has2 else outs_rows).append(arms)

    def rate2(subrows, arm):
        return 100 * sum(1 for a in subrows if a[arm]["ok1pct"]) / len(subrows)

    chk(h2 == ins["n"], f"recomputed inside-top5 n == {ins['n']} (got {h2})")
    chk(round(rate2(ins_rows, "A"), 1) == ins["A"] and round(rate2(ins_rows, "B"), 1) == ins["B"],
        "recomputed inside-top5 rates == e2e_subset.json")
    chk(round(rate2(outs_rows, "A"), 1) == outs["A"] and round(rate2(outs_rows, "B"), 1) == outs["B"],
        "recomputed primary-missing rates == e2e_subset.json")

    # full10k subset-vs-full numbers
    sub_ids = set(order[:2000])

    def ev(qids, thr):
        num = den = 0
        for l in full.open(encoding="utf-8"):
            r = json.loads(l)
            if r["query_id"] not in qids:
                continue
            rel = {d for d, g in Q[r["query_id"]].items() if g >= thr}
            if not rel:
                continue
            top = set(r["rank"][:5])
            num += len(rel.intersection(top)) / len(rel)
            den += 1
        return round(100 * num / den, 2), den

    a1s, a1f = ev(sub_ids, 1)[0], ev(set(Q), 1)[0]
    a2s, a2f = ev(sub_ids, 2)[0], ev(set(Q), 2)[0]
    chk((a1s, a1f) == (15.37, 15.39), f"full10k rel>=1 subset/full == 15.37/15.39 (got {a1s}/{a1f})")
    chk((a2s, a2f) == (22.17, 22.42), f"full10k rel==2 subset/full == 22.17/22.42 (got {a2s}/{a2f})")
    chk("15.37 vs 15.39" in README and "22.17 vs 22.42" in README and
        "15.37 vs 15.39" in RESULTS and "22.17 vs 22.42" in RESULTS,
        "subset-vs-full numbers quoted in README/RESULTS")
    chk(f"first 2,000 questions → {a1s:.2f}; full 10,000 → {a1f:.2f}" in RESULTS,
        "RESULTS footnote matches recomputed full10k numbers")
else:
    print("[skip] --queries not given: qrels-dependent checks skipped "
          "(subset split recomputation, full10k 15.37/15.39, query medians)")

# ---------------- optional pages statistics ----------------
if args.pages:
    P = [json.loads(l) for l in open(args.pages, encoding="utf-8")]
    reps = collections.Counter(p["report"] for p in P)
    pages_per = list(reps.values())
    chk(len(P) == 47820, f"pages == 47820 (got {len(P)})")
    chk(len(reps) == 494, f"reports == 494 (got {len(reps)})")
    chk(round(statistics.mean(pages_per), 1) == 96.8, f"mean pages/report == 96.8 (got {statistics.mean(pages_per):.1f})")
    chk(statistics.median(pages_per) == 100, f"median pages/report == 100 (got {statistics.median(pages_per)})")
    chk("96.8 pages on average (median 100)" in RESULTS,
        "page-size stats quoted in RESULTS")
else:
    print("[skip] --pages not given: report-size statistics skipped")

# ---------------- report ----------------
print(f"table cells checked: README {cells_readme}, RESULTS {cells_results}")
print(f"checks passed: {passed}, failed: {len(failed)}")
for f in failed:
    print("  FAIL:", f)
raise SystemExit(1 if failed else 0)
