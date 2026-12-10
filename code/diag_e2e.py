"""把 A/B 差异拆成「证据在不在 top-5」两层，看清损失来自检索还是模型。"""
import json
from collections import defaultdict

WORK = "ledger/work"
rows = [json.loads(l) for l in open(f"{WORK}/e2e_pair.jsonl", encoding="utf-8")]
by = defaultdict(dict)
for r in rows:
    by[r["query_id"]][r["arm"]] = r
paired = {q: a for q, a in by.items() if "A" in a and "B" in a}

best = {}
for l in open(f"{WORK}/runs_colbert_cbce_2000.jsonl", encoding="utf-8"):
    r = json.loads(l)
    best[r["query_id"]] = r

hit2 = hit1 = 0
inside, outside = [], []
for q, arms in paired.items():
    rec = best.get(q)
    if not rec:
        continue
    top5 = set(rec["rank"][:5])
    rel1 = {d for d, g in rec["qrels"].items() if g >= 1}
    rel2 = {d for d, g in rec["qrels"].items() if g == 2}
    has2 = bool(top5 & rel2)
    has1 = bool(top5 & rel1)
    hit2 += has2
    hit1 += has1
    (inside if has2 else outside).append((q, arms))

n = hit2 + len(outside)
print(f"n={n}｜top-5 含主源页(rel==2) 的题 {hit2} ({100*hit2/n:.0f}%)｜含任一相关页 {hit1} ({100*hit1/n:.0f}%)")


def rate(rows_, arm):
    if not rows_:
        return float("nan"), 0
    return 100 * sum(1 for _, a in rows_ if a[arm]["ok1pct"]) / len(rows_), len(rows_)


print(f"\n{'子集':22s}{'n':>5s}{'A ±1%':>9s}{'B ±1%':>9s}{'A-B':>8s}")
b_any = rate(list(paired.items()), "A")[0]
for name, sub in (("证据在 top-5 内", inside), ("证据不在 top-5", outside)):
    a, k = rate(sub, "A")
    b, _ = rate(sub, "B")
    print(f"{name:22s}{k:5d}{a:8.1f}%{b:8.1f}%{a-b:+8.1f}")

print("\nB 臂失败原因抽样（前 12 条未答对）")
shown = 0
for q, arms in paired.items():
    r = arms["B"]
    if r["ok1pct"]:
        continue
    tag = "空回复" if not (r["reply_tail"] or "").strip() else "有回复但未解析/答错"
    print(f"  {q[:34]:36s} {tag:16s} pred={r['pred']} gold={r['gold']:.4g}")
    shown += 1
    if shown >= 12:
        break
