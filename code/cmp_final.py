"""四臂 + ColBERT，两种相关性阈值全对照（rel>=1 vs 仅 rel==2=主源页）。"""
import json
import math
from collections import defaultdict

PAPER = {"BM25": (6.9, 18.5, 26.5, 32.4), "SPLADE": (9.9, 20.8, 27.2, 38.6),
         "ColBERT": (12.9, 27.9, 37.0, 47.5)}


def dcg(g):
    return sum(x / math.log2(i + 2) for i, x in enumerate(g))


def score(rows, thr):
    acc = defaultdict(list)
    for r in rows:
        rel = {d: g for d, g in r["qrels"].items() if g >= thr}
        if not rel:
            continue
        rank = r["rank"]
        for k in (1, 3, 5):
            acc[f"R@{k}"].append(sum(1 for d in rank[:k] if d in rel) / len(rel))
        acc["MRR"].append(next((1 / (i + 1) for i, d in enumerate(rank) if d in rel), 0.0))
        graded = [r["qrels"].get(d, 0) for d in rank]
        for k in (5, 10):
            ideal = dcg(sorted(r["qrels"].values(), reverse=True)[:k])
            acc[f"nDCG@{k}"].append(dcg(graded[:k]) / ideal if ideal > 0 else 0.0)
        acc["hit@5"].append(1 if any(d in rel for d in rank[:5]) else 0)
    return {k: 100 * sum(v) / len(v) for k, v in acc.items()}, len(acc["MRR"])


def load(path):
    seen, out = set(), []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["query_id"] in seen:
            continue
        seen.add(r["query_id"])
        out.append(r)
    return out


arms = {
    "我们的 BGE+BM25+CE(30)": "ledger/work/runs_v1536ce_2000.jsonl",
    "我们的 BGE+BM25+CE(80)": "ledger/work/runs_v1536ce80_2000.jsonl",
    "我们的 BM25+融合(无CE)": "ledger/work/runs_v1536_2000.jsonl",
    "我们的 ColBERT(纯)": "ledger/work/runs_colbert_cb_2000.jsonl",
}
data = {k: load(v) for k, v in arms.items()}

for thr, label in ((2, "仅 rel==2（主源页）— 能复现论文的口径"), (1, "rel>=1（含上下文页）")):
    print(f"\n=== 阈值：{label} ===")
    print(f"{'配置':26s}{'R@1':>7s}{'R@3':>7s}{'R@5':>7s}{'MRR':>7s}{'nDCG@5':>8s}{'hit@5':>7s}")
    for name, rows in data.items():
        m, n = score(rows, thr)
        print(f"{name:26s}{m['R@1']:7.2f}{m['R@3']:7.2f}{m['R@5']:7.2f}{m['MRR']:7.2f}"
              f"{m['nDCG@5']:8.2f}{m['hit@5']:7.2f}")
    if thr == 2:
        print(f"{'论文 BM25':26s}{PAPER['BM25'][0]:7.1f}{PAPER['BM25'][1]:7.1f}{PAPER['BM25'][2]:7.1f}{PAPER['BM25'][3]:7.1f}")
        print(f"{'论文 SPLADE':26s}{PAPER['SPLADE'][0]:7.1f}{PAPER['SPLADE'][1]:7.1f}{PAPER['SPLADE'][2]:7.1f}{PAPER['SPLADE'][3]:7.1f}")
        print(f"{'论文 ColBERT':26s}{PAPER['ColBERT'][0]:7.1f}{PAPER['ColBERT'][1]:7.1f}{PAPER['ColBERT'][2]:7.1f}{PAPER['ColBERT'][3]:7.1f}")
