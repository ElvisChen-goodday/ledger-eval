# Artifact schemas

No benchmark data is included. Every file is JSONL (one JSON object per line, UTF-8).

## `work/pages.jsonl` — page-level corpus (~173 MB, not shipped)

```json
{"doc_id": "NYSE_SHW_2017/page_0042", "report": "NYSE_SHW_2017",
 "page": 42, "nchars": 3823, "text": "<page markdown>"}
```

`doc_id` aligns exactly with the official qrels (`<EXCHANGE>_<TICKER>_<YEAR>/page_%04d`, page index
0-based). Self-check: 494 reports / 47,820 pages / 0 missing qrels entries.

## Official queries file (you supply it — see README)

```json
{"query_id": "SHW_accounts_receivable_2017", "query_text": "...", "answer_value": 2104600000.0,
 "company_name": "...", "kpi": "accounts_receivable", "ticker": "SHW", "year": 2017,
 "exchange": "NYSE", "industry": "...", "source": "edgar", "tag": "AccountsReceivableNetCurrent",
 "qrels": [{"doc_id": "NYSE_SHW_2017/page_0003", "relevance": 0},
           {"doc_id": "NYSE_SHW_2017/page_0042", "relevance": 2}]}
```

`relevance`: 0 = not relevant, 1 = contextual mention, 2 = primary source. The qrels list is the set
of **mined and graded candidate pages** for that query (median 9) — not a full-corpus annotation;
per trec_eval convention, unjudged pages count as irrelevant.

## `results/runs_*.jsonl` — our rankings (qrels stripped)

```json
{"query_id": "SHW_accounts_receivable_2017", "report": "NYSE_SHW_2017",
 "rank": ["NYSE_SHW_2017/page_0042", "NYSE_SHW_2017/page_0012", "..."],
 "n_pages": 86}
```

`rank` is the page ordering within that report (top 20). Combine with the official qrels and run
`code/rescore.py` to recompute every metric.

## `results/e2e_pair.jsonl` — the paired end-to-end experiment

```json
{"query_id": "...", "arm": "A|B", "gold": 2104600000.0, "pred": 2104555000.0,
 "raw": "ANSWER: 2104555000", "rel_err": 2.1e-05,
 "ok1pct": true, "ok005pct": true, "prompt_chars": 420318, "error": null,
 "reply_tail": "<last 160 chars of the reply>"}
```

Arm A receives the full report, arm B the top 5 retrieved pages — same model, same prompt, same
scoring.

## `results/metrics.json` — produced by `code/rescore.py`

```json
{"thresholds": {
   "rel>=2": {"tuned_ce_30": {"R@1": 13.80, "R@3": 28.24, "R@5": 37.10, "MRR": 40.77,
                              "nDCG@5": 29.38, "nDCG@10": 33.20, "hit@5": 56.65, "n": 2000}, "...": {}},
   "rel>=1": {"...": {}}},
 "paper": {"BM25": [6.9, 18.5, 26.5, 32.4, 22.1, 28.0], "...": []},
 "e2e_pair": {"A": {"n": 100, "ok1pct": 90.0, "ok005pct": 83.0},
              "B": {"n": 100, "ok1pct": 71.0, "ok005pct": 61.0}}}
```

## ColBERT index (`work/colbert_vecs.f16` + `colbert_meta.jsonl`, 9 GB, not shipped)

```
colbert_vecs.f16    contiguous fp16 [total_tokens, 128]  — one 128-d vector per token
colbert_meta.jsonl  {"doc_id": "...", "report": "...", "page": 42, "start": 123456, "n": 774}
```

`start`/`n` locate each page's token block inside the vector file. Scoring is MaxSim: for every
query token take the maximum similarity over the page's tokens, then sum over query tokens.
