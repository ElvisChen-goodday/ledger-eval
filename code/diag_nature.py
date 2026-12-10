"""LEDGER 的题目到底要不要算：tag 是否派生 + 题干里有没有计算类词。"""
import collections
import json
import re

rows = [json.loads(l) for l in open("ledger/work/queries.jsonl", encoding="utf-8")]
print(f"题 {len(rows)}")

tag = collections.Counter()
for r in rows:
    t = (r.get("tag") or "").strip()
    if t.startswith(("sum:", "avg:", "diff:", "abs:", "max:", "min:")) or "+" in t or "-" in t.split(":")[-1][:20] and ":" in t:
        tag["派生/组合 tag"] += 1
    elif ":" in t:
        tag["单 XBRL tag"] += 1
    else:
        tag["其他/无"] += 1
for k, v in tag.most_common():
    print(f"  {k:12s} {v:6d} ({100*v/len(rows):.1f}%)")

print("\n派生 tag 样例:")
seen = 0
for r in rows:
    t = r.get("tag") or ""
    if ":" in t and (t.split(":")[0] in ("sum", "diff", "avg") or "+" in t):
        print(f"  {r['kpi']:28s} {t[:60]}")
        seen += 1
        if seen >= 6:
            break

CALC = {
    "average/mean": r"\b(average|mean|per segment|per share)\b",
    "percent/%/ratio": r"(\bpercent\b|%|\bratio\b|\bmargin\b|\brate\b)",
    "change/growth": r"\b(change|growth|increase|decrease|decline|grew|rose|fell)\b",
}
print("\n题干里的计算类词:")
for name, pat in CALC.items():
    n = sum(1 for r in rows if re.search(pat, r["query_text"], re.I))
    print(f"  {name:16s} {n:6d} ({100*n/len(rows):.1f}%)")
n_any = sum(1 for r in rows if any(re.search(p, r["query_text"], re.I) for p in CALC.values()))
print(f"  任一            {n_any:6d} ({100*n_any/len(rows):.1f}%)")
print("\n典型题干:")
for r in rows[:3]:
    print("  -", r["query_text"])
