"""LEDGER 任务①：GTE-ModernColBERT 召回（MaxSim）→ 可选 CE 精排。

用法：
  python search_colbert.py [limit] ce=0|1 cand=30 tag=_x
输出：
  ledger/work/runs_colbert{tag}{_limit}.jsonl
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("ledger")
WORK = ROOT / "work"
DIM = 128


def main():
    from pylate import models

    limit = None
    flags = {}
    for a in sys.argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            flags[k] = v
        else:
            limit = int(a)
    use_ce = flags.get("ce", "1") != "0"
    cand = int(flags.get("cand", 30))
    tag = flags.get("tag", "" if use_ce else "_noce")

    # 向量（memmap，不占内存）
    vecs = np.memmap(WORK / "colbert_vecs.f16", dtype=np.float16, mode="r")
    vecs = vecs.reshape(-1, DIM)
    meta = [json.loads(l) for l in (WORK / "colbert_meta.jsonl").open(encoding="utf-8")]
    pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
    text_of = {p["doc_id"]: p["text"] for p in pages}
    by_rep = defaultdict(list)
    for m in meta:
        by_rep[m["report"]].append(m)
    queries = [json.loads(l) for l in (WORK / "queries.jsonl").open(encoding="utf-8")]
    if limit:
        queries = queries[:limit]
    print(f"token {vecs.shape[0]:,}｜页 {len(meta)}｜报告 {len(by_rep)}｜查询 {len(queries)}", flush=True)

    model = models.ColBERT(model_name_or_path="lightonai/GTE-ModernColBERT-v1", device="cuda")
    ce = None
    if use_ce:
        sys.path.insert(0, "ledger")
        from run_retrieval import CE
        ce = CE()

    out_path = WORK / f"runs_colbert{tag}{'' if not limit else f'_{limit}'}.jsonl"
    done = set()
    if out_path.exists():
        for l in out_path.open(encoding="utf-8"):
            done.add(json.loads(l)["query_id"])
    f = out_path.open("a", encoding="utf-8")
    t0 = time.time()
    n = miss = 0
    for row in queries:
        if row["query_id"] in done:
            continue
        rep = f"{row['exchange']}_{row['ticker']}_{row['year']}"
        if rep not in by_rep:
            miss += 1
            continue
        q = np.asarray(model.encode([row["query_text"]], is_query=True,
                                    show_progress_bar=False)[0], dtype=np.float32)
        scored = []
        for m in by_rep[rep]:
            d = vecs[m["start"]:m["start"] + m["n"]].astype(np.float32)
            # MaxSim: 每个 query token 取该页最像的 token，再求和
            sim = q @ d.T                      # (n_q, n_doc)
            scored.append((m["doc_id"], float(sim.max(axis=1).sum())))
        scored.sort(key=lambda x: -x[1])
        order = [d for d, _ in scored]
        if ce is not None:
            cand_ids = order[:cand]
            cs = ce.score(row["query_text"], [(d, text_of[d]) for d in cand_ids])
            ce_order = [d for d, _ in sorted(cs.items(), key=lambda x: -x[1])]
            fused = defaultdict(float)
            for r, d in enumerate(cand_ids):
                fused[d] += 0.5 / (60 + r + 1)
            for r, d in enumerate(ce_order):
                fused[d] += 0.5 / (60 + r + 1)
            order = [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])]

        rel = {g["doc_id"]: g["relevance"] for g in row["qrels"]}
        f.write(json.dumps({"query_id": row["query_id"], "report": rep,
                            "rank": order[:20], "qrels": rel,
                            "n_pages": len(by_rep[rep])}, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        if n % 100 == 0:
            el = time.time() - t0
            print(f"  {n}｜{el/n:.2f}s/题｜eta {el/n*(len(queries)-len(done)-n)/60:.0f} min", flush=True)
    f.close()
    print(f"完成 {n}｜缺报告 {miss}｜{out_path}", flush=True)


if __name__ == "__main__":
    main()
