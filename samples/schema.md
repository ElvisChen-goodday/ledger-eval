# 产物字段结构

不包含任何基准数据。所有文件均为 JSONL（一行一个 JSON，UTF-8）。

## `work/pages.jsonl`（切页后，约 173 MB，不随库分发）

```json
{"doc_id": "NYSE_SHW_2017/page_0042", "report": "NYSE_SHW_2017",
 "page": 42, "nchars": 3823, "text": "<markdown 页正文>"}
```

`doc_id` 与官方 qrels 完全对齐（`<EXCHANGE>_<TICKER>_<YEAR>/page_%04d`，页号 0 基）。
自检：494 份报告 / 47,820 页 / qrels 条目 0 缺失。

## 官方 queries 文件（自备，见 README）

```json
{"query_id": "SHW_accounts_receivable_2017", "query_text": "...", "answer_value": 2104600000.0,
 "company_name": "...", "kpi": "accounts_receivable", "ticker": "SHW", "year": 2017,
 "exchange": "NYSE", "industry": "...", "source": "edgar", "tag": "AccountsReceivableNetCurrent",
 "qrels": [{"doc_id": "NYSE_SHW_2017/page_0003", "relevance": 0},
           {"doc_id": "NYSE_SHW_2017/page_0042", "relevance": 2}]}
```

`relevance`：0 = 不相关，1 = 上下文提及，2 = 主源页。每题的 qrels 是被挖掘并判定的**候选页**（中位 9 条），不是全页标注——未判定页按 trec_eval 惯例视为不相关。

## `results/runs_*.jsonl`（我们的排序，**已去掉 qrels**）

```json
{"query_id": "SHW_accounts_receivable_2017", "report": "NYSE_SHW_2017",
 "rank": ["NYSE_SHW_2017/page_0042", "NYSE_SHW_2017/page_0012", "..."],
 "n_pages": 86}
```

`rank` 是该报告内的页排序（前 20）。配合官方 qrels 即可用 `code/rescore.py` 重算全部指标。

## `results/e2e_pair.jsonl`（端到端配对实验）

```json
{"query_id": "...", "arm": "A|B", "gold": 2104600000.0, "pred": 2104555000.0,
 "raw": "ANSWER: 2104555000", "rel_err": 2.1e-05,
 "ok1pct": true, "ok005pct": true, "prompt_chars": 420318, "error": null,
 "reply_tail": "<回复末尾 160 字符>"}
```

A 臂喂整份报告，B 臂喂检索出的前 5 页；两臂同模型、同 prompt、同判分。

## `results/metrics.json`（由 `code/rescore.py` 生成）

```json
{"thresholds": {
   "rel>=2": {"tuned_ce_30": {"R@1": 13.80, "R@3": 28.24, "R@5": 37.10, "MRR": 40.77,
                              "nDCG@5": 29.38, "nDCG@10": 33.20, "hit@5": 56.65, "n": 2000}, "...": {}},
   "rel>=1": {"...": {}}},
 "paper": {"BM25": [6.9, 18.5, 26.5, 32.4, 22.1, 28.0], "...": []},
 "e2e_pair": {"A": {"n": 100, "ok1pct": 90.0, "ok005pct": 83.0},
              "B": {"n": 100, "ok1pct": 71.0, "ok005pct": 61.0}}}
```

## ColBERT 索引（`work/colbert_vecs.f16` + `colbert_meta.jsonl`，9 GB，不随库分发）

```
colbert_vecs.f16   连续 fp16 [总token, 128]   —— 每个 token 一个 128 维向量
colbert_meta.jsonl {"doc_id": "...", "report": "...", "page": 42, "start": 123456, "n": 774}
```

`start`/`n` 是该页在向量文件里的区间；打分时对 query 的每个 token 在页内所有 token 上取最大相似度再求和（MaxSim）。
