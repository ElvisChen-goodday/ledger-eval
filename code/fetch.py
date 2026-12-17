#!/usr/bin/env python3
"""Fetch the LEDGER eval split: 494 report files (.mmd) + 10,000 queries with qrels.

Run from the repository root. Files are written under `ledger/` (the layout every other
script in `code/` expects):

    ledger/mmd/<REPORT>.mmd        report text, one file per report (page split markers inside)
    ledger/work/queries.jsonl      one JSON query object per line, `qrels` included

Only the report text and query rows are fetched; the embedded `report_full_text` column
of the parquet shards is skipped. The list of 494 report files is `mmd_list.txt`, stored
next to this script.

Optional: set `LEDGER_PROXY=http://host:port` to route requests through an HTTP proxy.

Usage:
    python code/fetch.py                  # reports + queries
    python code/fetch.py --queries-only   # queries only
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

_PROXY = os.environ.get("LEDGER_PROXY", "").strip()
PROXIES = {"http": _PROXY, "https": _PROXY} if _PROXY else None

ROOT = Path("ledger")
MMD = ROOT / "mmd"
WORK = ROOT / "work"
MMD.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

MMD_LIST = Path(__file__).resolve().parent / "mmd_list.txt"

BASE = ("https://huggingface.co/datasets/artefactory/ledger-long-context-KPI-QA/"
        "resolve/main/")
DS = "https://datasets-server.huggingface.co/rows"
COLS = ("query_id,query_text,answer_value,company_name,kpi,ticker,year,exchange,"
        "industry,source,tag,qrels")


def get_mmd(rel):
    name = rel.rsplit("/", 1)[-1]
    out = MMD / name
    if out.exists() and out.stat().st_size > 5000:
        return 0
    for _ in range(4):
        try:
            r = requests.get(BASE + rel, proxies=PROXIES, timeout=120)
            if r.status_code == 200 and len(r.content) > 5000:
                out.write_bytes(r.content)
                return 1
        except Exception:
            pass
        time.sleep(2)
    return -1


def fetch_rows():
    out = WORK / "queries.jsonl"
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            done.add(json.loads(line)["query_id"])
    n_new = 0
    with out.open("a", encoding="utf-8") as f:
        for off in range(0, 10000, 100):
            params = {"dataset": "artefactory/ledger-long-context-KPI-QA", "config": "eval",
                      "split": "test", "offset": off, "length": 100, "columns": COLS}
            for attempt in range(5):
                try:
                    r = requests.get(DS, params=params, proxies=PROXIES, timeout=120)
                    if r.status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(3)
            else:
                print(f"  [warn] offset {off} failed", flush=True)
                continue
            rows = r.json().get("rows", [])
            if not rows:
                print(f"  [warn] offset {off} empty", flush=True)
                continue
            for item in rows:
                row = item["row"]
                if row["query_id"] in done:
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_new += 1
            f.flush()
            if off % 1000 == 0:
                print(f"  queries {off}/10000", flush=True)
    return n_new


if __name__ == "__main__":
    rels = [l.strip() for l in MMD_LIST.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"mmd files to fetch: {len(rels)}", flush=True)
    if "--queries-only" not in sys.argv:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(get_mmd, rels))
        ok, skip, fail = res.count(1), res.count(0), res.count(-1)
        print(f"mmd: new {ok} / cached {skip} / failed {fail} | {time.time() - t0:.0f}s",
              flush=True)
        if fail:
            print("  failed sample:", [rels[i] for i, v in enumerate(res) if v == -1][:5],
                  flush=True)
    t0 = time.time()
    n = fetch_rows()
    total = sum(1 for _ in (WORK / "queries.jsonl").open(encoding="utf-8"))
    print(f"queries: +{n} new, {total} total | {time.time() - t0:.0f}s", flush=True)
