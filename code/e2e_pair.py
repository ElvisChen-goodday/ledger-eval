"""LEDGER 任务②改造版：整份报告 vs 我们检索的 top-5（配对实验）。

A 臂：整份报告（约 126k token）
B 臂：ColBERT→CE 最优配置排出的前 5 页（约 10k token）
同模型（Qwen4）、同 prompt、同判分（±1% / ±0.05%）。

用法：Q4_KEY=... python e2e_pair.py [N] [--arms A,B]
输出：ledger/work/e2e_pair.jsonl（可续跑）
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

WORK = Path("ledger/work")
BASE = os.environ.get("Q4_BASE", "http://192.168.1.48:8001/v1")
MODEL = os.environ.get("Q4_MODEL", "Qwen4-35B-A3B-NVFP4")
KEY = os.environ["Q4_KEY"]

SYS = ("You are a financial analyst. You are given pages from a company's annual report in markdown. "
       "Answer the question with a single number, expressed in ABSOLUTE units "
       "(if the table is in thousands, multiply by 1000; if in millions, by 1e6). "
       "Keep reasoning to at most one short calculation, then finish with the final line:\n"
       "ANSWER: <number>")

NUM = re.compile(r"[-+]?[\d,]*\.?\d+")


def parse_answer(text):
    m = re.findall(r"ANSWER:\s*([^\n]+)", text or "")
    if not m:
        return None, None
    tail = m[-1]
    nums = NUM.findall(tail.replace(" ", ""))
    if not nums:
        return None, tail.strip()[:40]
    try:
        return float(nums[-1].replace(",", "")), tail.strip()[:40]
    except ValueError:
        return None, tail.strip()[:40]


def call(prompt, max_tokens=512):
    last = ""
    for attempt in range(4):
        r = requests.post(f"{BASE}/chat/completions",
                          headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                          json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": max_tokens, "temperature": 0,
                                "chat_template_kwargs": {"enable_thinking": False}},
                          timeout=900)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        last = msg.get("content") or ""
        if not last.strip():
            # thinking 模式下正文可能在 reasoning_content
            last = msg.get("reasoning_content") or ""
        if last.strip():
            return last
        time.sleep(2 * (attempt + 1))
    return last


def rel_err(pred, gold):
    if pred is None or gold in (None, 0):
        return None
    return abs(pred - gold) / abs(gold)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    arms = "AB"
    for a in sys.argv[2:]:
        if a.startswith("arms="):
            arms = a.split("=", 1)[1]

    qs = [json.loads(l) for l in (WORK / "queries.jsonl").open(encoding="utf-8")][:n]
    pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
    by_rep = {}
    for p in pages:
        by_rep.setdefault(p["report"], []).append(p)
    for v in by_rep.values():
        v.sort(key=lambda x: x["page"])
    text_of = {p["doc_id"]: p["text"] for p in pages}
    best = {}
    for l in (WORK / "runs_colbert_cbce_2000.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        best[r["query_id"]] = r["rank"]

    out = WORK / "e2e_pair.jsonl"
    done = set()
    if out.exists():
        for l in out.open(encoding="utf-8"):
            r = json.loads(l)
            done.add((r["query_id"], r["arm"]))
    f = out.open("a", encoding="utf-8")
    t0 = time.time()
    for i, row in enumerate(qs, 1):
        rep = f"{row['exchange']}_{row['ticker']}_{row['year']}"
        plist = by_rep.get(rep, [])
        if not plist:
            continue
        gold = float(row["answer_value"])
        for arm in arms:
            if (row["query_id"], arm) in done:
                continue
            if arm == "A":
                body = "\n\n".join(f"[page {p['page']}]\n{p['text']}" for p in plist)[:600000]
            else:
                ids = best.get(row["query_id"], [])[:5]
                body = "\n\n".join(f"[page {d.rsplit('_', 1)[1]}]\n{text_of[d]}" for d in ids)[:40000]
            prompt = f"{SYS}\n\n--- Document ---\n{body}\n--- End ---\n\nQ: {row['query_text']}\nA:"
            try:
                reply = call(prompt)
                err = None
            except Exception as e:
                reply, err = f"__ERROR__ {e}", str(e)
            pred, raw = parse_answer(reply)
            e = rel_err(pred, gold)
            f.write(json.dumps({"query_id": row["query_id"], "arm": arm, "gold": gold,
                                "pred": pred, "raw": raw, "rel_err": e,
                                "ok1pct": e is not None and e <= 0.01,
                                "ok005pct": e is not None and e <= 0.0005,
                                "prompt_chars": len(prompt), "error": err,
                                "reply_tail": (reply or "")[-160:]}, ensure_ascii=False) + "\n")
            f.flush()
        if i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(qs)}｜{el/i:.1f}s/题（两臂）｜eta {el/i*(len(qs)-i)/60:.0f} min", flush=True)
    f.close()
    print(f"完成｜{out}", flush=True)


if __name__ == "__main__":
    main()
