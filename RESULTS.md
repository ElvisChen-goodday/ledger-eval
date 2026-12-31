# LEDGER external validation: our retrieval stack vs the paper's baselines

Data: [LEDGER](https://github.com/artefactory/LEDGER) (arXiv 2606.13100) eval split — 494 annual
reports, 47,820 pages, evaluated on a **2,000-question subset**.

Provenance: the §3–§4 tables and the end-to-end headline rates come from `code/rescore.py`
(which writes `results/metrics.json`) using the shipped rankings, `results/e2e_pair.jsonl` and
the official qrels. The paired counts and error buckets in §5 come from `code/score_e2e.py`,
the top-5 subset split from `code/diag_e2e.py`, the candidate ceiling from `code/cand_recall.py`
(`results/candidate_recall.json`), and the full-scale representativeness check from
`results/full10k_dense512_noce.jsonl`. Latency (§8) and page token-length figures are
single-machine measurements, not produced by a shipped script. `verify_results.py` re-checks
every number quoted here against those files (stdlib only; `--queries` adds the qrels-dependent
checks).

## TL;DR

**Under the convention that reproduces the paper (primary-source pages, rel==2), the
configuration selected on our 2,000-question eval subset reaches R@5 42.42 (R@1 16.55, R@3
32.93). This is exploratory: candidate depth and architecture were compared and selected on
the same 2,000 questions; there is no separate dev/held-out split. The paper's baselines are
over 10,000 questions and the comparison is not matched. The fine-tuned reranker is the
decisive component (+15.95pp R@5); an off-the-shelf reranker is worse than no reranker at
all. End to end, feeding the retrieved 5 pages scores 19pp below feeding the full report
(71% vs 90%), and 10pp of that loss remains even when the right page was retrieved.**

We make **no MRR or nDCG@10 claim**: MRR does not reproduce even for our own ColBERT
reimplementation (39.86 vs the paper's 47.5) and nDCG@10 is slightly below the paper (37.72 vs
38.3).

## 1. Task and protocol

| Item | Value |
|---|---|
| Task | Page-level KPI retrieval: (question, report) → rank all pages of that report |
| Corpus | `.mmd` split on `<--- Page Split --->`; **doc_id = `<EXCHANGE>_<TICKER>_<YEAR>/page_NNNN`** (0-based) |
| Alignment check | 494 reports / 47,820 pages (matches the paper's eval page count); missing qrels entries: **0** |
| Report size | 96.8 pages on average (median 100) |
| Relevance | TREC graded qrels 0/1/2; median 8 judged pages per query, of which **rel≥1 median 4** and **rel==2 (primary source) median 2** |
| Metrics | R@1/3/5, MRR, nDCG@5/10 (trec_eval semantics — Recall is the *fraction of relevant pages retrieved*, not hit rate) |

## 2. Metric convention: the paper's Recall@k counts primary-source pages

We implemented GTE-ModernColBERT ourselves (pylate; 1,000-character chunks encoded, merged per
page; MaxSim at query time).

| Metric | Our ColBERT (rel==2) | Paper ColBERT | Diff |
|---|---|---|---|
| R@1 | 12.48 | 12.9 | −0.4 |
| R@3 | 27.06 | 27.9 | −0.8 |
| R@5 | 36.87 | 37.0 | −0.1 |
| MRR | 39.86 | 47.5 | −7.6 |

Three recall points match within 1pp ⇒ **the paper's "relevant" means primary-source pages**.
Scoring against rel≥1 understates our own numbers by roughly 12pp, which is enough to turn a 5pp
lead into a 7pp deficit. MRR does not line up cleanly (the paper's 47.5 sits outside both our
rel==2 value of 39.86 and our rel≥1 value of 45.08), so **we make no strong MRR claim**.

## 3. Main results (exploratory; 2,000 questions, rel==2 = paper convention)

> **Exploratory, not held-out.** All six arms were compared on the same 2,000-question eval
> subset; `cand=30`/`80` and the two-stage `ColBERT → CE(30)` choice were selected on this
> subset. The selected row is a post-selection result for this subset, not an untouched test
> estimate.

| Configuration | R@1 | R@3 | R@5 | MRR | nDCG@5 | nDCG@10 | hit@5 |
|---|---|---|---|---|---|---|---|
| Fusion, no CE | 9.01 | 18.06 | 24.26 | 28.47 | 18.85 | 22.15 | 40.05 |
| + CE base (untrained, cand 30) | 6.39 | 14.77 | 21.15 | 26.66 | 17.04 | 21.34 | 38.55 |
| + CE fine-tuned (cand 30) | 13.80 | 28.24 | 37.10 | 40.77 | 29.38 | 33.20 | 56.65 |
| + CE fine-tuned (cand 80) | 15.29 | 32.03 | 41.45 | 44.95 | 32.89 | 36.92 | 62.80 |
| ColBERT only | 12.48 | 27.06 | 36.87 | 39.86 | 28.32 | 31.34 | 57.95 |
| **ColBERT → CE fine-tuned (30)** | **16.55** | **32.93** | **42.42** | **47.78** | **34.11** | **37.72** | **65.55** |

Official baselines from the paper (10,000 questions):

| Method | R@1 | R@3 | R@5 | MRR | nDCG@5 | nDCG@10 | hit@5 |
|---|---|---|---|---|---|---|---|
| Paper BM25 | 6.9 | 18.5 | 26.5 | 32.4 | 22.1 | 28.0 | — |
| Paper SPLADE | 9.9 | 20.8 | 27.2 | 38.6 | 24.5 | 28.3 | — |
| Paper ColBERT | 12.9 | 27.9 | 37.0 | 47.5 | 33.3 | 38.3 | — |

## 4. Same predictions scored with rel≥1 (stricter: includes pages that merely mention the value)

| Configuration | R@1 | R@3 | R@5 | MRR | nDCG@5 | nDCG@10 | hit@5 |
|---|---|---|---|---|---|---|---|
| Fusion, no CE | 6.00 | 12.52 | 16.75 | 32.77 | 18.85 | 22.15 | 45.90 |
| + CE base (untrained, cand 30) | 4.75 | 10.70 | 15.23 | 31.71 | 17.04 | 21.34 | 45.40 |
| + CE fine-tuned (cand 30) | 9.41 | 19.33 | 25.25 | 46.22 | 29.38 | 33.20 | 61.90 |
| + CE fine-tuned (cand 80) | 10.38 | 21.79 | 28.40 | 50.50 | 32.89 | 36.92 | 68.15 |
| ColBERT only | 8.32 | 18.71 | 25.47 | 45.08 | 28.32 | 31.34 | 64.05 |
| **ColBERT → CE fine-tuned (30)** | 11.11 | 22.75 | 29.55 | 53.25 | 34.11 | 37.72 | 71.40 |

The ordering is identical under both thresholds, so the conclusions do not depend on the choice
of convention.

## 5. End-to-end paired experiment (Task 2 reframed: full report vs our top-5 pages)

100 questions, same Qwen4-35B, same prompt, same scoring (±1% / ±0.05%). Arm A receives the full
report (~420k characters, ≈110k tokens); arm B receives the top 5 pages from ColBERT → CE
(~23k characters, ≈6.2k tokens).

| Metric | A full report | B top-5 pages | A−B |
|---|---|---|---|
| ±1% accuracy | **90.0%** | **71.0%** | **+19.0** |
| ±0.05% accuracy | 83.0% | 61.0% | +22.0 |
| Answered | 100% | 100% | 0 |

The paper's Task 2 reference (Qwen3.6-27B, full-report extraction) is recall 91.4 / precision 93.5 —
**arm A is already at that level**, so 71.0% is the realistic figure for "retrieve, then answer".

Paired outcome (±1%): both right 67 | **A right / B wrong 23** | A wrong / B right 4 | both wrong 6.

Split by whether a primary-source page made it into the top 5:

| Subset | n | A | B | A−B |
|---|---|---|---|---|
| Primary page in top-5 | 49 | 87.8% | 77.6% | +10.2 |
| Primary page missing | 51 | 92.2% | 64.7% | +27.5 |

- **+10.2pp** — even with the right page retrieved, 5 pages are worse than the full report
  (context dilution, missing adjacent tables and footnotes).
- **+27.5pp** — the extra cost of a retrieval miss; B still reaches 64.7% because rel=1 pages
  often contain the number too.

Error shape (`code/score_e2e.py` on `results/e2e_pair.jsonl`): the relative-error bucket
10%–10× — the script's proxy for "wrong row / wrong year" — holds **23 of 100** arm-B answers
versus **7 of 100** arm-A answers (79% vs 70% of each arm's misses). The 5-page arm's extra
misses are concentrated there: 19 more misses overall (10 → 29), 16 more in this bucket (7 → 23).
The bucket is an error-magnitude proxy, not an observed "which row was read" label.

> Pitfall: Qwen4-35B-A3B enables thinking by default; with `max_tokens=256` the reasoning fills the budget
> and `content` comes back empty (44% empty replies, initially misread as "retrieval failure").
> Fix: send `chat_template_kwargs={"enable_thinking": False}`, use `max_tokens≥512`, and fall back
> to `reasoning_content` when `content` is empty.

## 6. Ablations

| Variable | Change | R@5 (rel==2) |
|---|---|---|
| Dense encoding length\* | 512 → 1536 (bge-m3 tokens: median 1,000/page, p99 2,629) | 15.37 → 16.75 (+1.38) |
| Candidate depth | 30 → 80 (what the CE sees) | 37.10 → 41.45 (+4.35) |
| CE fine-tuning | base → our fine-tuned checkpoint | 21.15 → 37.10 (**+15.95**) |
| Using CE at all | none → fine-tuned CE | 24.26 → 37.10 (+12.84) |
| Two-stage retrieval | CE(80) → ColBERT → CE(30) | 41.45 → 42.42 (+0.97, at half the latency) |

These ablations are exploratory and share the same 2,000-question eval subset used for
selection; they are not independent confirmation of the selected configuration.

\*Measured under **rel≥1**, not rel==2: the 512-token arm is a fusion-only 10,000-question run
(`results/full10k_dense512_noce.jsonl`: first 2,000 questions → 15.37; full 10,000 → 15.39;
rel==2 on the same split: 22.17 → 22.42), and 16.75 is the `rel>=1` "Fusion, no CE" row of §4.
The 1,536 limit fully covers 88.4% of pages; 11.6% are truncated.

Candidate ceiling (`results/candidate_recall.json`, 2,000 questions, fused ranking without CE,
`rel>=1`): 49.21% at k=30, 68.11% at k=80, 71.14% at k=120 — depth saturates around 80 (the
last +40 candidates buy +3.0pp of ceiling), so the remaining gap is a scoring problem rather
than a candidate-coverage problem. Under `rel==2`: 68.18% / 92.31% / 96.20%. The same file
keeps the first-1,500 prefix (48.85% / 68.02% / 71.27%), the figures an earlier draft quoted.

## 7. Negative results

| Attempt | Outcome |
|---|---|
| Off-the-shelf Qwen3-Reranker-0.6B | **Worse than no reranker** (R@5 21.15 vs 24.26) — a generic reranker demotes numeric pages |
| Dense encoding 512 → 1536 | Only +1.38pp (rel≥1) — encoding length was never the bottleneck |
| Candidate depth 80 → 120 | Ceiling gains only +3.0pp (`rel>=1`: 68.11 → 71.14; `rel==2`: 92.31 → 96.20); diminishing returns |
| ColBERT as the retriever only | R@5 36.87, **below** fusion + fine-tuned CE (41.45) |

## 8. Cost and latency

| Configuration | Query latency | Index |
|---|---|---|
| Paper ColBERT | 87 ms (4 GPUs) | — |
| Our ColBERT (single GPU) | 0.27 s | 9.09 GB / 35.5M tokens |
| BGE+BM25+CE(30) | 1.7 s | 98 MB |
| **ColBERT → CE(30)** | **~2.1 s** | 9.09 GB |
| BGE+BM25+CE(80) | 4.07 s | 98 MB |

ColBERT index build: 47,820 pages / 19.7 minutes / 9.09 GB fp16.

Latency figures are single-machine measurements from the author's run logs (one RTX 5070 Ti
class GPU); no script in this repo re-measures them.

## 9. Limitations

- **2,000 of 10,000 questions only.** On the one arm run at full scale (512-token fusion-only,
  rel≥1) the subset tracks the full set: 15.37 vs 15.39 (rel==2: 22.17 vs 22.42) —
  `results/full10k_dense512_noce.jsonl`. Absolute numbers must still be labelled as a subset.
- **Configuration selection is not held-out.** `cand=30`/`80`, CE base/tuned, ColBERT-only and
  the two-stage `ColBERT → CE(30)` choice were compared on the same 2,000 eval questions used
  for the headline; no separate dev split was used. The selected configuration is post-selection
  and should be treated as exploratory until confirmed on a separate held-out split. The paper's
  baselines are over 10,000 questions, so the R@5 comparison is cross-subset, not matched.
- The end-to-end paired experiment has **100 questions** and a single model (Qwen4-35B-A3B
  NVFP4), with no
  cross-model check; arm A sends ~420k characters per call. The 100 questions are the first 100
  of the same 2,000-question eval file, and arm B uses top-5 pages from the configuration
  selected on that subset; the 19pp gap is an internal paired contrast, not a held-out
  generalization estimate.
- MRR could not be aligned with the paper: its 47.5 lies outside both our ColBERT rel==2 value
  (39.86) and its rel≥1 value (45.08), so no MRR claim is made; nDCG@10 is slightly below the
  paper (37.72 vs 38.3).
- Pages are encoded/reranked with a 1,536-token limit (bge-m3 median page 1,000 tokens, p99
  2,629); 11.6% of pages are truncated at 1,536.
- Latency is ~24× the paper's ColBERT (though 2× faster than our own CE(80)).
- Our ColBERT reproduction is a single-GPU implementation; its throughput is not comparable to the
  official 4-GPU setup.
- LEDGER contains almost no arithmetic (1.4% of questions contain a calculation word, 0.2%
  carry a derived/combined XBRL tag — `code/diag_nature.py`), so it is **not** interchangeable
  with benchmarks where 100% of questions require a formula.

## 10. Reproduce

```bash
python code/fetch.py                         # 494 .mmd files + 10,000 queries with qrels
python code/build_pages.py                   # .mmd -> page jsonl + qrels alignment check
python code/run_retrieval.py encode 1536     # BGE-M3 page vectors (~15 min)
python code/run_retrieval.py search 2000 ce=1 celimit=2000 cand=80 \
        vec=pages_vec_1536.npy tag=_v1536ce80
python code/encode_colbert.py                # ColBERT index (19.7 min / 9.09 GB)
python code/search_colbert.py 2000 ce=1 cand=30 tag=_cbce
python code/rescore.py --runs results --queries ledger/work/queries.jsonl
python code/cand_recall.py 2000              # -> results/candidate_recall.json
python code/diag_e2e.py --queries ledger/work/queries.jsonl   # -> results/e2e_subset.json
python verify_results.py --queries ledger/work/queries.jsonl  # docs vs results/ (stdlib only)
```

## 11. Files

| File | Contents |
|---|---|
| `results/runs_v1536_2000.jsonl` | fusion only, no CE |
| `results/runs_basece_2000.jsonl` | CE base (untrained) |
| `results/runs_v1536ce_2000.jsonl` | fine-tuned CE, 30 candidates |
| `results/runs_v1536ce80_2000.jsonl` | fine-tuned CE, 80 candidates |
| `results/runs_colbert_cb_2000.jsonl` | ColBERT only |
| `results/runs_colbert_cbce_2000.jsonl` | ColBERT → CE two-stage |
| `results/e2e_pair.jsonl` | end-to-end paired experiment (A full report / B top-5, 100 each) |
| `results/metrics.json` | §3/§4 retrieval tables + end-to-end headline rates, written by `code/rescore.py` |
| `results/candidate_recall.json` | candidate ceiling (fused top-k before CE), `code/cand_recall.py`, 2,000 questions, both thresholds + 1,500 prefix |
| `results/e2e_subset.json` | top-5 subset split (49 / 51 etc.), written by `code/diag_e2e.py` from `e2e_pair.jsonl` + `runs_colbert_cbce_2000.jsonl` + qrels |
| `results/full10k_dense512_noce.jsonl` | 512-token fusion-only rankings for all 10,000 questions (qrels stripped): subset-vs-full check; not listed in `rescore.py`'s `FILES` map, so `rescore.py` ignores it |
