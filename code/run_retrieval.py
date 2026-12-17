"""LEDGER Task 1（页级 KPI 检索）复现我们的检索栈。

协议与官方一致：给定 (question, report) → 在该报告的所有页里排序。
我们的栈：BGE-M3 稠密 + BM25 → RRF → Qwen3-Reranker 精排 → RRF(α=0.5) → top-k
官方基线：BM25 / SPLADE / ColBERT（Recall@k、MRR、nDCG@5/10）

用法：
  python run_retrieval.py encode   # 页向量（47820 页，约 10 分钟）
  python run_retrieval.py search   # 检索 + 打分（约 30 分钟）
  python run_retrieval.py all
"""
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("ledger")
WORK = ROOT / "work"
VEC_NAME = "pages_vec.npy"      # 由 CLI 的 vec= 覆盖
BGE = "BAAI/bge-m3"
CE_PATH = "models/qwen3_reranker_unified"   # override with env CE_MODEL
TOK = re.compile(r"[a-z0-9]+")


def log(msg):
    print(msg, flush=True)


# ─────────────────────────── encode ───────────────────────────
def encode(max_len=512, batch=32, out=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    out = out or WORK / f"pages_vec_{max_len}.npy"
    pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
    log(f"页数 {len(pages)}｜max_len={max_len} batch={batch}｜输出 {out}")
    tok = AutoTokenizer.from_pretrained(BGE)
    mdl = AutoModel.from_pretrained(BGE, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    vecs = np.zeros((len(pages), 1024), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(pages), batch):
            chunk = pages[s:s + batch]
            e = tok([p["text"] or " " for p in chunk], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to("cuda")
            v = mdl(**e).last_hidden_state[:, 0].float()
            v = torch.nn.functional.normalize(v, dim=-1)
            vecs[s:s + len(chunk)] = v.cpu().numpy().astype(np.float16)
            if (s // batch) % 100 == 0:
                el = time.time() - t0
                done = s + len(chunk)
                log(f"  {done}/{len(pages)}｜{done/el:.0f} 页/秒｜eta {(len(pages)-done)/max(done/el,1e-9)/60:.0f} min")
    np.save(out, vecs)
    (WORK / "pages_meta.jsonl").write_text(
        "\n".join(json.dumps({"i": i, "doc_id": p["doc_id"], "report": p["report"],
                              "page": p["page"]}) for i, p in enumerate(pages)), encoding="utf-8")
    log(f"向量已存 {vecs.shape}｜{out.stat().st_size/1e6:.0f} MB")


# ─────────────────────────── search ───────────────────────────
class CE:
    TPL = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
           "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
           "<|im_end|>\n<|im_start|>user\n<Instruct>: {ins}\n<Query>: {q}\n<Document>: {d}"
           "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    INS = "Given a financial question, retrieve the report page that contains the answer"
    YES, NO = 9693, 2152

    def __init__(self, path=None, max_len=1024, batch=16):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        path = path or os.environ.get("CE_MODEL", CE_PATH)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.mdl = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
        self.max_len, self.batch = max_len, batch
        log(f"[CE] loaded {path}")

    def score(self, query, docs):
        """docs: list[(doc_id, text)] → {doc_id: score}（长页切 2 段取 max，与主栈一致）"""
        pairs = []
        for did, txt in docs:
            if len(txt) <= 3200:
                if len(txt.strip()) >= 20:
                    pairs.append((did, txt))
            else:
                lines = txt.split("\n")
                half, acc = len(txt) / 2, 0
                parts = [[], []]
                for l in lines:
                    parts[0 if acc < half else 1].append(l)
                    acc += len(l) + 1
                for p in parts:
                    t = "\n".join(p)[:3200]
                    if len(t.strip()) >= 20:
                        pairs.append((did, t))
        if not pairs:
            return {}
        out = {}
        with self.torch.no_grad():
            for s in range(0, len(pairs), self.batch):
                b = pairs[s:s + self.batch]
                enc = self.tok([self.TPL.format(ins=self.INS, q=query, d=d) for _, d in b],
                               return_tensors="pt", padding=True, truncation=True,
                               max_length=self.max_len, add_special_tokens=False).to("cuda")
                hs = self.mdl.model(**enc).last_hidden_state
                idx = enc["attention_mask"].sum(1) - 1
                lg = self.mdl.lm_head(hs[self.torch.arange(len(b)), idx])
                v = (lg[:, self.YES] - lg[:, self.NO]).float().cpu().numpy()
                for (did, _), x in zip(b, v):
                    out[did] = max(out.get(did, -9e9), float(x))
        return out


def rrf(rank_lists, k=60, w=None):
    w = w or [1.0] * len(rank_lists)
    acc = defaultdict(float)
    for lst, wt in zip(rank_lists, w):
        for r, did in enumerate(lst):
            acc[did] += wt / (k + r + 1)
    return acc


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def main_search(limit=None, cand=30, topk_eval=20, use_ce=True, ce_limit=None, tag=""):
    from rank_bm25 import BM25Okapi
    import torch
    from transformers import AutoModel, AutoTokenizer

    pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
    vecs = np.load(WORK / VEC_NAME)
    queries = [json.loads(l) for l in (WORK / "queries.jsonl").open(encoding="utf-8")]
    if limit:
        queries = queries[:limit]
    log(f"页 {len(pages)}｜查询 {len(queries)}")

    by_rep = defaultdict(list)
    for i, p in enumerate(pages):
        by_rep[p["report"]].append(i)
    log(f"报告 {len(by_rep)}")

    # BM25：每报告一个索引
    bm25 = {}
    t0 = time.time()
    for rep, idxs in by_rep.items():
        corpus = [TOK.findall(pages[i]["text"].lower()) for i in idxs]
        bm25[rep] = (BM25Okapi(corpus), idxs)
    log(f"BM25 索引 {len(bm25)} 份｜{time.time()-t0:.0f}s")

    tok = AutoTokenizer.from_pretrained(BGE)
    mdl = AutoModel.from_pretrained(BGE, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    def embed(q):
        with torch.no_grad():
            e = tok([q], padding=True, truncation=True, max_length=512,
                    return_tensors="pt").to("cuda")
            v = mdl(**e).last_hidden_state[:, 0].float()
            return torch.nn.functional.normalize(v, dim=-1)[0].cpu().numpy()

    ce = CE() if use_ce else None
    out_path = WORK / f"runs{tag}{'' if not limit else f'_{limit}'}.jsonl"
    done = set()
    if out_path.exists():
        for l in out_path.open(encoding="utf-8"):
            done.add(json.loads(l)["query_id"])
    f = out_path.open("a", encoding="utf-8")
    t0 = time.time()
    n = 0
    miss_rep = 0
    for qi, row in enumerate(queries):
        if row["query_id"] in done:
            continue
        rep = f"{row['exchange']}_{row['ticker']}_{row['year']}"
        if rep not in by_rep:
            rep = f"{row['exchange']}_{row['ticker']}_{int(float(row['year']))}"
        if rep not in by_rep:
            miss_rep += 1
            continue
        idxs = by_rep[rep]
        # 稠密
        qv = embed(row["query_text"])
        dv = vecs[idxs].astype(np.float32) @ qv
        dense_order = [idxs[j] for j in np.argsort(-dv)[:100]]
        # BM25
        scores = bm25[rep][0].get_scores(TOK.findall(row["query_text"].lower()))
        bm_order = [idxs[j] for j in np.argsort(-np.asarray(scores))[:100]]
        # 粗排融合 → 候选
        fused = rrf([[pages[i]["doc_id"] for i in dense_order],
                     [pages[i]["doc_id"] for i in bm_order]])
        cand_ids = [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])[:cand]]
        # CE 精排（可关闭；ce_limit 只会对前 N 题做，其余只走融合）
        do_ce = use_ce and (ce_limit is None or n < ce_limit)
        if do_ce:
            id2i = {pages[i]["doc_id"]: i for i in idxs}
            docs = [(d, pages[id2i[d]]["text"]) for d in cand_ids]
            cs = ce.score(row["query_text"], docs)
            ce_order = [d for d, _ in sorted(cs.items(), key=lambda x: -x[1])]
            # 粗排 rank 与 CE rank 再融合（与主栈同：α=0.5）
            final = rrf([cand_ids, ce_order], w=[0.5, 0.5])
            rank = [d for d, _ in sorted(final.items(), key=lambda x: -x[1])]
        else:
            rank = cand_ids

        rel = {g["doc_id"]: g["relevance"] for g in row["qrels"]}
        f.write(json.dumps({"query_id": row["query_id"], "report": rep,
                            "rank": rank[:20], "qrels": rel,
                            "n_pages": len(idxs)}, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        if n % 100 == 0:
            el = time.time() - t0
            log(f"  {n}/{len(queries)-len(done)}｜{el/n:.2f}s/题｜eta {el/n*(len(queries)-len(done)-n)/60:.0f} min")
    f.close()
    log(f"完成 {n}｜缺报告 {miss_rep}｜输出 {out_path}")


def score_run(path):
    """trec_eval 口径：Recall@k = |rel∩topk| / |rel|（不是命中率），MRR = 首个相关页倒数名次，
    nDCG 用 0/1/2 分级增益。额外报 hit@5 以便和「命中率」口径区分。"""
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
    acc = defaultdict(list)
    for r in rows:
        rel = {d: g for d, g in r["qrels"].items() if g >= 1}
        rank = r["rank"]
        if not rel:
            continue
        hits = [1 if d in rel else 0 for d in rank]
        for k in (1, 3, 5):
            got = sum(1 for d in rank[:k] if d in rel)
            acc[f"R@{k}"].append(got / len(rel))
            acc[f"hit@{k}"].append(1 if got else 0)
        rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
        acc["MRR"].append(rr)
        graded = [r["qrels"].get(d, 0) for d in rank]
        for k in (5, 10):
            ideal = dcg(sorted([g for g in r["qrels"].values()], reverse=True)[:k])
            acc[f"nDCG@{k}"].append(dcg(graded[:k]) / ideal if ideal > 0 else 0.0)
    log("")
    log(f"{path}｜{len(rows)} 题")
    res = {}
    for k in ("R@1", "R@3", "R@5", "MRR", "nDCG@5", "nDCG@10", "hit@5"):
        v = 100 * sum(acc[k]) / len(acc[k])
        res[k] = v
        log(f"  {k:8s} {v:6.3f}")
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    flags = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    pos = [a for a in sys.argv[2:] if "=" not in a]
    limit = int(pos[0]) if pos else None
    if cmd in ("encode", "all"):
        encode(max_len=int(pos[0]) if cmd == "encode" and pos else 512)
    if cmd in ("search", "all"):
        if "vec" in flags:
            VEC_NAME = flags["vec"]
        use_ce = flags.get("ce", "1") != "0"
        ce_limit = int(flags["celimit"]) if "celimit" in flags else None
        tag = flags.get("tag", "" if use_ce else "_noce")
        cand = int(flags.get("cand", 30))
        main_search(limit=limit, cand=cand, use_ce=use_ce, ce_limit=ce_limit, tag=tag)
        score_run(WORK / f"runs{tag}{'' if not limit else f'_{limit}'}.jsonl")
    if cmd == "score":
        score_run(sys.argv[2])
