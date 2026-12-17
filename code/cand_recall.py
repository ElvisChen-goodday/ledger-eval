"""Candidate ceiling: how much of the relevant-page mass sits in the fused top-k.

CE can only rerank what it is given, so recall@k of the fused ranking (dense + BM25 -> RRF,
no CE) is a hard upper bound for any CE operating at candidate depth k. Reported for both
qrel thresholds (rel>=1 and rel==2); one query encode each, no generation.

Usage (from the directory that contains `ledger/`, e.g. the repo root after fetch.py):
    python code/cand_recall.py [LIMIT] [OUT.json]
Default LIMIT=2000, default OUT=results/candidate_recall.json.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_retrieval import TOK, WORK, BGE, rrf

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/candidate_recall.json")
KS = (10, 20, 30, 50, 80, 120)
THRESHOLDS = (("rel>=1", 1), ("rel==2", 2))
PREFIX = 1500

pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
vecs = np.load(WORK / "pages_vec_1536.npy")
queries = [json.loads(l) for l in (WORK / "queries.jsonl").open(encoding="utf-8")][:LIMIT]
print(f"pages {len(pages)} | queries {len(queries)}", flush=True)

by_rep = defaultdict(list)
for i, p in enumerate(pages):
    by_rep[p["report"]].append(i)

t0 = time.time()
bm25 = {}
for rep, idxs in by_rep.items():
    bm25[rep] = (BM25Okapi([TOK.findall(pages[i]["text"].lower()) for i in idxs]), idxs)
print(f"BM25 index {len(bm25)} reports | {time.time() - t0:.0f}s", flush=True)

import torch
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained(BGE)
mdl = AutoModel.from_pretrained(BGE, dtype=torch.bfloat16, device_map="cuda").eval()

acc = {name: {"recall": defaultdict(list), "hit": defaultdict(list)}
       for name, _ in THRESHOLDS}
t0 = time.time()
for qi, row in enumerate(queries):
    rep = f"{row['exchange']}_{row['ticker']}_{row['year']}"
    idxs = by_rep.get(rep)
    if not idxs:
        continue
    with torch.no_grad():
        e = tok([row["query_text"]], padding=True, truncation=True, max_length=512,
                return_tensors="pt").to("cuda")
        qv = torch.nn.functional.normalize(mdl(**e).last_hidden_state[:, 0].float(), dim=-1)[0].cpu().numpy()
    dv = vecs[idxs].astype(np.float32) @ qv
    dense = [idxs[j] for j in np.argsort(-dv)[:200]]
    sc = bm25[rep][0].get_scores(TOK.findall(row["query_text"].lower()))
    bm = [idxs[j] for j in np.argsort(-np.asarray(sc))[:200]]
    fused = rrf([[pages[i]["doc_id"] for i in dense], [pages[i]["doc_id"] for i in bm]])
    order = [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])]
    for name, thr in THRESHOLDS:
        rel = {g["doc_id"] for g in row["qrels"] if g["relevance"] >= thr}
        if not rel:
            continue
        for k in KS:
            top = set(order[:k])
            acc[name]["recall"][k].append(len(rel & top) / len(rel))
            acc[name]["hit"][k].append(1 if (rel & top) else 0)
    if (qi + 1) % 500 == 0:
        print(f"  {qi + 1}/{len(queries)} | {time.time() - t0:.0f}s", flush=True)


def summarize(vals, n):
    return {
        "n": n,
        "recall@k": {str(k): round(100 * sum(vals["recall"][k][:n]) / n, 2) for k in KS},
        "hit@k": {str(k): round(100 * sum(vals["hit"][k][:n]) / n, 1) for k in KS},
    }


out = {"limit": LIMIT, "ks": list(KS),
       "method": "RRF(dense top-200, BM25 top-200) over the query's report pages; no CE; "
                 "candidate-only upper bound; recall@k = share of threshold-relevant pages in top-k",
       "thresholds": {}}
print(f"\ncandidate ceiling (limit={LIMIT}, prefix={PREFIX})")
for name, _ in THRESHOLDS:
    vals = acc[name]
    full = summarize(vals, len(vals["recall"][KS[0]]))
    pref = summarize(vals, min(PREFIX, full["n"]))
    out["thresholds"][name] = {"full": full, f"prefix_{PREFIX}": pref}
    print(f"{name}: n={full['n']} R@k=" + " ".join(f"{full['recall@k'][str(k)]:.2f}" for k in KS))
    print(f"{name}: n={pref['n']} (prefix {PREFIX}) R@k=" + " ".join(f"{pref['recall@k'][str(k)]:.2f}" for k in KS))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(f"wrote {OUT}")
