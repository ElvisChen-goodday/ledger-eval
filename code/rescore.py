"""重算所有指标：把本仓库的排序结果（results/*.jsonl）与 LEDGER 官方 qrels 对齐。

本仓库不分发基准标注（qrels）；你需要自备 queries 文件，
格式为 JSONL，每行 {"query_id": ..., "qrels": [{"doc_id": ..., "relevance": 0|1|2}, ...]}。
获取方式见 README「准备官方标注」一节（10 行代码，直接从 HF 读 parquet）。

用法：
  python code/rescore.py --runs results --queries /path/to/ledger_queries.jsonl
输出：
  控制台表格 + results/metrics.json
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

PAPER = {"BM25": (6.9, 18.5, 26.5, 32.4, 22.1, 28.0),
         "SPLADE": (9.9, 20.8, 27.2, 38.6, 24.5, 28.3),
         "ColBERT": (12.9, 27.9, 37.0, 47.5, 33.3, 38.3)}
ARMS = [("fusion_no_ce", "融合后直出（无 CE）"),
        ("base_ce_30", "+ CE 基座（未微调，候选30）"),
        ("tuned_ce_30", "+ CE 微调（候选30）"),
        ("tuned_ce_80", "+ CE 微调（候选80）"),
        ("colbert", "ColBERT 纯"),
        ("colbert_ce30", "ColBERT → CE 微调(30)")]
FILES = {"fusion_no_ce": "runs_v1536_2000.jsonl", "base_ce_30": "runs_basece_2000.jsonl",
         "tuned_ce_30": "runs_v1536ce_2000.jsonl", "tuned_ce_80": "runs_v1536ce80_2000.jsonl",
         "colbert": "runs_colbert_cb_2000.jsonl", "colbert_ce30": "runs_colbert_cbce_2000.jsonl"}
KEYS = ("R@1", "R@3", "R@5", "MRR", "nDCG@5", "nDCG@10", "hit@5")


def dcg(g):
    return sum(x / math.log2(i + 2) for i, x in enumerate(g))


def metrics(rows, thr):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--queries", required=True)
    args = ap.parse_args()

    qrels = {}
    for line in open(args.queries, encoding="utf-8"):
        q = json.loads(line)
        qrels[q["query_id"]] = {g["doc_id"]: g["relevance"] for g in q["qrels"]}

    out = {"thresholds": {}, "paper": PAPER}
    for thr in (2, 1):
        table = {}
        print(f"\n=== 阈值 rel=={thr}{'（主源页，可与论文对比）' if thr == 2 else '（含上下文提及页）'} ===")
        print(f"{'配置':30s}" + "".join(f"{k:>9s}" for k in KEYS))
        for key, label in ARMS:
            path = Path(args.runs) / FILES[key]
            if not path.exists():
                continue
            rows, seen = [], set()
            for line in path.open(encoding="utf-8"):
                r = json.loads(line)
                if r["query_id"] in seen or r["query_id"] not in qrels:
                    continue
                seen.add(r["query_id"])
                r["qrels"] = qrels[r["query_id"]]
                rows.append(r)
            m, n = metrics(rows, thr)
            table[key] = {**m, "n": n}
            print(f"{label:30s}" + "".join(f"{m[k]:9.2f}" for k in KEYS))
        out["thresholds"][f"rel>={thr}"] = table

    e2e = Path(args.runs) / "e2e_pair.jsonl"
    if e2e.exists():
        by = defaultdict(dict)
        for line in e2e.open(encoding="utf-8"):
            r = json.loads(line)
            by[r["query_id"]][r["arm"]] = r
        paired = [a for a in by.values() if "A" in a and "B" in a]
        res = {}
        for arm in ("A", "B"):
            n = len(paired)
            res[arm] = {"n": n,
                        "ok1pct": 100 * sum(1 for a in paired if a[arm]["ok1pct"]) / n,
                        "ok005pct": 100 * sum(1 for a in paired if a[arm]["ok005pct"]) / n}
        out["e2e_pair"] = res
        print(f"\n=== 端到端配对（{res['A']['n']} 题）===")
        print(f"A 整报告    ±1% {res['A']['ok1pct']:.1f}%｜±0.05% {res['A']['ok005pct']:.1f}%")
        print(f"B top-5 页  ±1% {res['B']['ok1pct']:.1f}%｜±0.05% {res['B']['ok005pct']:.1f}%")

    Path(args.runs, "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(f"\n写入 {Path(args.runs)/'metrics.json'}")


if __name__ == "__main__":
    main()
