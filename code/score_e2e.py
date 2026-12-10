"""配对实验判分：A 臂（整报告）vs B 臂（检索 top-5）。"""
import json
import math
import statistics as st
from collections import defaultdict

rows = [json.loads(l) for l in open("ledger/work/e2e_pair.jsonl", encoding="utf-8")]
by = defaultdict(dict)
for r in rows:
    by[r["query_id"]][r["arm"]] = r

paired = {q: a for q, a in by.items() if "A" in a and "B" in a}
print(f"配对题数 {len(paired)}（A {sum(1 for r in rows if r['arm']=='A')} / B {sum(1 for r in rows if r['arm']=='B')}）\n")


def stats(arm):
    rs = [a[arm] for a in paired.values()]
    n = len(rs)
    ok1 = sum(1 for r in rs if r["ok1pct"])
    ok005 = sum(1 for r in rs if r["ok005pct"])
    answered = sum(1 for r in rs if r["pred"] is not None)
    errs = [r["rel_err"] for r in rs if r["rel_err"] is not None]
    return {"n": n, "ok1": 100 * ok1 / n, "ok005": 100 * ok005 / n,
            "answered": 100 * answered / n,
            "med_err": 100 * st.median(errs) if errs else float("nan"),
            "ok1_n": ok1, "ok005_n": ok005}


a, b = stats("A"), stats("B")
print(f"{'':16s}{'A 整报告':>12s}{'B 检索top5':>12s}{'A-B':>9s}")
print(f"{'n':16s}{a['n']:12d}{b['n']:12d}")
print(f"{'±1% 正确率':14s}{a['ok1']:11.1f}%{b['ok1']:11.1f}%{a['ok1']-b['ok1']:+8.1f}")
print(f"{'±0.05% 正确率':13s}{a['ok005']:11.1f}%{b['ok005']:11.1f}%{a['ok005']-b['ok005']:+8.1f}")
print(f"{'有回答':14s}{a['answered']:11.1f}%{b['answered']:11.1f}%{a['answered']-b['answered']:+8.1f}")
print(f"{'相对误差中位':12s}{a['med_err']:11.3f}%{b['med_err']:11.3f}%")

print("\n成对一致性（±1% 判定）")
tab = defaultdict(int)
for q, arms in paired.items():
    tab[(bool(arms["A"]["ok1pct"]), bool(arms["B"]["ok1pct"]))] += 1
print(f"  两臂都对        {tab[(True, True)]:4d}")
print(f"  A 对 B 错       {tab[(True, False)]:4d}   ← 检索造成的损失")
print(f"  A 错 B 对       {tab[(False, True)]:4d}   ← 检索反而帮上")
print(f"  两臂都错        {tab[(False, False)]:4d}")

print("\n错误分桶（相对误差）")
def bucket(e):
    if e is None:
        return "无回答/未解析"
    if e <= 0.0005:
        return "≤0.05%（可接受）"
    if e <= 0.01:
        return "0.05–1%"
    if e <= 0.1:
        return "1–10%"
    if e <= 10:
        return "10%–10×（选错行/年）"
    return "≥10×（单位缩放错）"

for arm in ("A", "B"):
    c = defaultdict(int)
    for r in paired.values():
        c[bucket(a2["rel_err"] if (a2 := r[arm]) else None)] += 1
    print(f"\n{arm} 臂：")
    for k in ("≤0.05%（可接受）", "0.05–1%", "1–10%", "10%–10×（选错行/年）", "≥10×（单位缩放错）", "无回答/未解析"):
        if c[k]:
            print(f"  {k:24s}{c[k]:4d}  ({100*c[k]/len(paired):.1f}%)")
