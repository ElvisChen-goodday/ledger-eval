"""LEDGER .mmd → 页级语料。doc_id 与 qrels 对齐：<REPORT>/page_0003（0 基）。"""
import json
from pathlib import Path

ROOT = Path("ledger")
MMD = ROOT / "mmd"
WORK = ROOT / "work"
SPLIT = "<--- Page Split --->"

rows = []
bad = []
for p in sorted(MMD.glob("*.mmd")):
    t = p.read_text(encoding="utf-8", errors="ignore")
    parts = t.split(SPLIT)
    stem = p.stem
    for i, chunk in enumerate(parts):
        rows.append({"doc_id": f"{stem}/page_{i:04d}", "report": stem,
                     "page": i, "nchars": len(chunk), "text": chunk})
    if len(parts) < 2:
        bad.append(stem)

out = WORK / "pages.jsonl"
with out.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

reports = len({r["report"] for r in rows})
empty = sum(1 for r in rows if r["nchars"] < 50)
print(f"报告 {reports}｜页 {len(rows)}｜平均 {len(rows)/max(reports,1):.1f} 页/报告")
print(f"近空页(<50 字符) {empty}｜无分页标记的报告 {len(bad)} {bad[:3]}")
print(f"写入 {out}（{out.stat().st_size/1e6:.1f} MB）")

# 与 qrels 对齐自检
q = WORK / "queries.jsonl"
if q.exists():
    have = {r["doc_id"] for r in rows}
    miss = tot = 0
    maxpage = 0
    for line in q.open(encoding="utf-8"):
        d = json.loads(line)
        for g in d["qrels"]:
            tot += 1
            if g["doc_id"] not in have:
                miss += 1
            else:
                maxpage = max(maxpage, int(g["doc_id"].rsplit("_", 1)[1]))
    print(f"qrels 条目 {tot}｜在我们的页集合里找不到 {miss}（{100*miss/max(tot,1):.3f}%）")
    print(f"qrels 引用的最大页码 {maxpage}")
