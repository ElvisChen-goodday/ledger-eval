# LEDGER page retrieval: two-stage ColBERT → cross-encoder

An evaluation of a "dense + lexical recall → cross-encoder rerank" retrieval stack on the eval
split of [LEDGER](https://github.com/artefactory/LEDGER) (arXiv 2606.13100 — 4,999 annual reports,
a long-context retrieval/extraction benchmark). It answers three questions:

1. What convention does the paper's Recall@k actually use?
2. Can an off-the-shelf reranker be dropped in?
3. How much does feeding 5 retrieved pages cost compared with feeding the full report?

**Short answer:** under the convention that reproduces the paper (primary-source pages, rel==2),
the configuration selected on our 2,000-question eval subset reaches R@5 42.42 (R@1 16.55,
R@3 32.93). This is **exploratory**: candidate depth and architecture were compared and selected
on the same 2,000 questions; there is no separate dev/held-out split. The paper's 37.0 R@5 is
over 10,000 questions, so this is not a matched comparison and does not establish held-out
superiority. No MRR or nDCG@10 claim is made: MRR does not reproduce even for our ColBERT
reimplementation (39.86 vs 47.5) and nDCG@10 sits slightly below the paper (37.72 vs 38.3).
**The fine-tuned reranker is the decisive component (+15.95pp R@5); an off-the-shelf reranker
is worse than no reranker at all.** End to end, 5 pages cost 19pp versus the full report.

---

## Main results (exploratory; 2,000 questions, rel==2 = paper convention)

> **Exploratory, not held-out.** All six arms were compared on the same 2,000-question eval
> subset; `cand=30`/`80` and the two-stage `ColBERT → CE(30)` choice were selected on this
> subset. The selected row is a post-selection result for this subset, not an untouched test
> estimate.

| Configuration | R@1 | R@3 | R@5 | MRR | nDCG@5 | hit@5 |
|---|---|---|---|---|---|---|
| Fusion, no CE | 9.01 | 18.06 | 24.26 | 28.47 | 18.85 | 40.05 |
| + CE base (untrained) | 6.39 | 14.77 | 21.15 | 26.66 | 17.04 | 38.55 |
| + CE fine-tuned (cand 30) | 13.80 | 28.24 | 37.10 | 40.77 | 29.38 | 56.65 |
| + CE fine-tuned (cand 80) | 15.29 | 32.03 | 41.45 | 44.95 | 32.89 | 62.80 |
| ColBERT only | 12.48 | 27.06 | 36.87 | 39.86 | 28.32 | 57.95 |
| **ColBERT → CE(30)** | **16.55** | **32.93** | **42.42** | **47.78** | **34.11** | **65.55** |
| *Paper ColBERT (10k questions)* | *12.9* | *27.9* | *37.0* | *47.5* | *33.3* | — |

## Three findings

**① The paper's Recall@k counts primary-source pages.** Reimplementing GTE-ModernColBERT gives
12.48 / 27.06 / 36.87 under rel==2, matching the paper's 12.9 / 27.9 / 37.0 within 1pp on all three
recall points; under rel≥1 it matches nothing. The two conventions differ by ~12pp on identical
predictions — enough to turn a 5pp lead into a 7pp deficit.

**② An untrained reranker is a net negative.** Stock `Qwen3-Reranker-0.6B` scores R@5 21.15,
below the no-reranker baseline of 24.26. Fine-tuned on a *different* benchmark (FinLongDocQA) it
reaches 37.10 — **+15.95pp**. A generic reranker reorders by semantic relevance and demotes pages
that are mostly numeric tables.

**③ Feeding 5 pages costs 19pp.** Same model (Qwen4-35B-A3B served in NVFP4, see note below),
same prompt: full report (≈110k tokens) scores **90.0%** at ±1%, our top-5 pages (≈6.2k tokens)
score **71.0%**. Decomposed: when the primary page *is* in the top-5 the gap is still 10.2pp
(right page, but 5 pages are not enough); when it is missing the gap is 27.5pp. Error magnitudes
shift too: answers with relative error in the 10%–10× bucket (`score_e2e.py`'s proxy for "wrong
row / wrong year") go from 7/100 to 23/100 (79% vs 70% of each arm's misses).

Model note: Qwen4-35B-A3B here is the NVFP4 checkpoint
[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (quantized
from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)).

## Repository layout

```
code/      fetching, page splitting, both retrievers, scoring, diagnostics (12 scripts)
results/   per-arm rankings (no benchmark labels), the paired end-to-end run, metrics.json
samples/   field schemas for every intermediate artifact
RESULTS.md full report: ablations, negative results, reproduction commands
```

**No LEDGER questions or relevance labels are redistributed here** (their licence governs that).
`results/*.jsonl` contain only our output (`query_id` + `rank`); combine them with the official
qrels to recompute every number, see below.

## Reproduce

```bash
pip install -r requirements.txt    # transformers / rank_bm25 / pylate / huggingface_hub / pyarrow

# 1) data: 494 reports + 10,000 queries with qrels (skips the embedded report text; ~6 s)
python code/fetch.py
python code/build_pages.py         # .mmd -> page jsonl, plus a qrels alignment check (expect 0 missing)

# 2) dense index + retrieval
export CE_MODEL=/path/to/qwen3_reranker_unified   # fine-tuned Qwen3-Reranker-0.6B directory
python code/run_retrieval.py encode 1536
python code/run_retrieval.py search 2000 ce=1 celimit=2000 cand=80 \
        vec=pages_vec_1536.npy tag=_v1536ce80

# 3) ColBERT two-stage
python code/encode_colbert.py      # 47,820 pages / 35.5M tokens / 9.09 GB / ~20 min
python code/search_colbert.py 2000 ce=1 cand=30 tag=_cbce

# 4) recompute every metric (reads rankings + official labels only, runs no model)
python code/rescore.py --runs results --queries ledger/work/queries.jsonl
python code/diag_e2e.py --queries ledger/work/queries.jsonl
python verify_results.py --queries ledger/work/queries.jsonl
```

`rescore.py` is the script that produced `results/metrics.json` (the main tables and the
end-to-end headline rates). Other numbers in `RESULTS.md` come from `code/score_e2e.py` (paired
counts, error buckets), `code/diag_e2e.py` (top-5 subset split), `code/cand_recall.py`
(`results/candidate_recall.json`) and `results/full10k_dense512_noce.jsonl` (subset-vs-full
check). Latency and page-token figures are single-machine measurements, not script output.
`verify_results.py` re-checks these numbers against the shipped files (stdlib only; `--queries`
adds the qrels-dependent checks).

The end-to-end script talks to any OpenAI-compatible server serving Qwen4-35B-A3B:
`Q4_BASE=http://host:8000/v1 Q4_KEY=... python code/e2e_pair.py` (set `Q4_MODEL` if the served
model name differs).

### Official labels: fallback path

`code/fetch.py` already writes `ledger/work/queries.jsonl` (the 10,000 rows with `qrels`).
If the datasets-server API is unreachable, read the parquet shards directly instead:

```python
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq, json
fs = HfFileSystem()
cols = ["query_id", "query_text", "answer_value", "company_name", "kpi", "ticker",
        "year", "exchange", "industry", "source", "tag", "qrels"]
base = "datasets/artefactory/ledger-long-context-KPI-QA/eval"
# do NOT use eval/data.parquet: old schema, no qrels column
with open("ledger/work/queries.jsonl", "w", encoding="utf-8") as g:
    for i in range(10):
        with fs.open(f"{base}/data-{i:05d}-of-00010.parquet", "rb") as f:
            t = pq.ParquetFile(f).read(columns=cols)
        for r in t.to_pylist():
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
```

## Audit artifacts

Retrospective application of the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval):

- [Evaluation Card](docs/evaluation-card.md) — claim, population, configuration, paired decision and boundaries
- [Claim Register](docs/claim-register.csv) — claim → artifact → verifier → limitation
- [G0–G5 Gap Audit](docs/gap-audit.md) — what is supported by shipped artifacts vs what remains partial

These documents do not change the reported results.

## Limitations

- **2,000 of 10,000 questions.** The subset tracks the full set on the one arm run at full scale
  (512-token fusion-only, rel≥1: 15.37 vs 15.39; rel==2: 22.17 vs 22.42 —
  `results/full10k_dense512_noce.jsonl`), but absolute numbers must be labelled as a subset.
- **Configuration selection is not held-out.** `cand=30`/`80`, CE base/tuned, ColBERT-only and
  the two-stage `ColBERT → CE(30)` choice were compared on the same 2,000 eval questions used
  for the headline; no separate dev split was used. The selected configuration is therefore
  post-selection and should be treated as exploratory until confirmed on a separate held-out
  split. The paper's baselines are over 10,000 questions, so the R@5 comparison is cross-subset,
  not matched.
- MRR could not be aligned with the paper: its 47.5 lies outside both our ColBERT rel==2 value
  (39.86) and its rel≥1 value (45.08), so **no MRR claim**; nDCG@10 is slightly below the paper
  (37.72 vs 38.3).
- Latency: ~2.1 s/query for the two-stage stack, roughly 24× the paper's ColBERT (87 ms, 4 GPUs);
  the ColBERT index is 9.09 GB.
- The end-to-end paired experiment covers 100 questions and a single model (Qwen4-35B-A3B
  NVFP4). The 100 questions are the first 100 of the same 2,000-question eval file, and arm B
  uses top-5 pages from the configuration selected on that subset; the 19pp gap is an internal
  paired contrast, not a held-out generalization estimate.
- Pages are truncated at 1,536 bge-m3 tokens when encoded/reranked; that fully covers 88.4% of
  pages (median page 1,000 tokens, p99 2,629), so 11.6% lose their tail.
- LEDGER contains almost no arithmetic (1.4% of questions contain a calculation word, 0.2% carry
  a derived/combined XBRL tag — `code/diag_nature.py`); it is not interchangeable with benchmarks
  where every question needs a formula.

## Licence

Code: MIT (see `LICENSE`). The LEDGER dataset, report text and relevance labels belong to their
original authors and are not included here.
