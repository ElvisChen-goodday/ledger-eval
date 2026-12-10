"""候选深度能买到什么：在融合排序的前 k 页里，包含了多少比例的相关页。

CE 只能在候选里重排，所以「候选召回@k」就是 CE 的硬上限。
纯 CPU + 一次 query 编码，不跑生成。
"""
import json
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, "ledger")
from run_retrieval import TOK, WORK, BGE, rrf

from rank_bm25 import BM25Okapi

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
KS = (10, 20, 30, 50, 80, 120)

pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
vecs = np.load(WORK / "pages_vec_1536.npy")
queries = [json.loads(l) for l in (WORK / "queries.jsonl").open(encoding="utf-8")][:LIMIT]
print(f"页 {len(pages)}｜查询 {len(queries)}")

by_rep = defaultdict(list)
for i, p in enumerate(pages):
    by_rep[p["report"]].append(i)

t0 = time.time()
bm25 = {}
for rep, idxs in by_rep.items():
    bm25[rep] = (BM25Okapi([TOK.findall(pages[i]["text"].lower()) for i in idxs]), idxs)
print(f"BM25 索引 {len(bm25)} 份｜{time.time()-t0:.0f}s", flush=True)

import torch
from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained(BGE)
mdl = AutoModel.from_pretrained(BGE, dtype=torch.bfloat16, device_map="cuda").eval()

acc = defaultdict(list)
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
    rel = {g["doc_id"] for g in row["qrels"] if g["relevance"] >= 1}
    if not rel:
        continue
    for k in KS:
        top = set(order[:k])
        acc[k].append(len(rel & top) / len(rel))
        acc[f"hit{k}"].append(1 if (rel & top) else 0)
    if (qi + 1) % 500 == 0:
        print(f"  {qi+1}/{len(queries)}｜{time.time()-t0:.0f}s", flush=True)

print(f"\n候选覆盖（{len(acc[KS[0]])} 题）")
print(f"{'k':>5s}{'Recall@k':>10s}{'hit@k':>9s}")
for k in KS:
    print(f"{k:5d}{100*sum(acc[k])/len(acc[k]):9.2f}%{100*sum(acc[f'hit{k}'])/len(acc[f'hit{k}']):8.1f}%")
