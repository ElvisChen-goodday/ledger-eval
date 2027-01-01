# Evaluation Card — LEDGER page retrieval and end-to-end context (retrospective)

> Public self-audit using the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval). It was written after the runs, not as a pre-run contract.

## 1. Claim and scope

- **Claim:** On a 2,000-question subset of LEDGER eval, the selected `ColBERT → CE(30)` configuration reaches **R@5 42.42** under `rel==2` (primary-source pages). This is **exploratory**: the configuration was selected on the same 2,000 questions, with no separate dev split.
- **Secondary finding:** Full report vs top-5 pages changes ±1% accuracy from **90.0% to 71.0%** on 100 paired questions (same model, same prompt).
- **Primary metric:** R@5 under `rel==2`; paired end-to-end ±1% accuracy.
- **Decision requested:** publish as a retrieval and context-cost study; **not** a held-out or SOTA claim.
- **Owner:** Ziyin Chen.
- **Date / commit:** 2027-01-01 / `17f17e4`.

## 2. Data and population

- **Dataset / version:** LEDGER eval split; 494 reports / 47,820 pages; 10,000 queries with qrels; evaluation subset is 2,000 of 10,000.
- **Split:** no separate dev/held-out split for the reported 2,000; the same subset is used to compare and select configurations.
- **Gold audit:** official TREC graded qrels; no independent re-adjudication artifact is shipped; no dataset hash recorded.
- **Leakage check:** no gold in prompt; however, **test-set reuse / configuration-selection bias** is present because depth, architecture and reranker were chosen on the same 2,000 questions.
- **n:** 2,000 queries for retrieval; 100 of those for the paired end-to-end run; 47,820 pages total.

## 3. Configuration

- **Retriever / index:** GTE-ModernColBERT page-level index; 1,000-character chunks merged per page; BGE-M3 dense fallback; BM25; RRF.
- **Router / filters:** N/A — no router.
- **Reranker:** Qwen3-Reranker-0.6B, fine-tuned on FinLongDocQA; `cand=30` selected.
- **Generator:** Qwen4-35B-A3B (NVFP4 API) for the end-to-end check.
- **Judge:** no LLM judge; deterministic ±1% / ±0.05% scoring for numeric answers.
- **K / pool size / context budget:** retrieval top-5 pages sent to the generator; 1,536-token page encoding limit; full-report arm ~110k tokens.
- **Seed / environment lock:** single-GPU implementation; reproducibility depends on external LEDGER data and local model checkpoints; no config hash.

## 4. Retrieval and context

| Check | Result | Oracle? | Notes |
|---|---:|---|---|
| Pages / reports | 47,820 pages / 494 reports | no | alignment check: 0 missing qrels entries |
| Candidate recall — `rel==2` | 68.18% at 30 candidates; 92.31% at 80 | no | `candidate_recall.json`; 2,000 queries |
| Candidate recall — `rel>=1` | 49.21% at 30; 68.11% at 80 | no | same predictions rescored |
| Selected R@5 — `rel==2` | **42.42%** | no | ColBERT → CE(30) |
| Selected R@5 — `rel>=1` | 29.55% | no | same predictions, alternative threshold |
| Recall@1 / @3 | 16.55 / 32.93 | no | selected arm |
| MRR / nDCG@10 | 47.78 / 37.72 | no | MRR not claimed: paper 47.5 does not align |
| Gold-in-context coverage | N/A | N/A | e2e checks top-5 rather than a separate context metric |
| Truncation | 11.6% of pages truncated at 1,536 tokens | no | median page 1,000 tokens |
| Oracle ceiling | N/A | N/A | no oracle evidence claim |

## 5. Generation and judge

- **Numeric / table tasks:** end-to-end ±1% accuracy 90.0% full report vs 71.0% top-5; ±0.05% 83.0% vs 61.0%; 100 questions.
- **Narrative tasks:** N/A.
- **Judge:** none; numeric correctness is deterministic. No judge calibration needed.
- **Paired outcome (±1%):** both right 67, full-report-only right 23, top-5-only right 4, both wrong 6; exact McNemar p=3.11e-4; 95% CI [10, 29]pp.

## 6. Paired decision

| Metric | Baseline | Treatment | Delta | p / CI | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|
| Retrieval R@5 | Fusion no CE 24.26 | ColBERT → CE(30) 42.42 | +18.16pp | not reported for retrieval | n/a | n/a |
| E2E ±1% | top-5 71.0 | full report 90.0 | +19.0pp | p=3.11e-4; CI [10,29]pp | 23 | 4 |

- **Selection caveat:** retrieval configuration was selected on the same 2,000 questions; the selected row is post-selection.
- **Decision:** publish as **exploratory**; do not call it held-out or matched to the paper's 10,000-question table.

## 7. Cost and latency

- **End-to-end context:** full report ~420k characters / ~110k tokens; top-5 ~23k characters / ~6.2k tokens.
- **Calls / rounds:** not separately metered; one generation call per arm.
- **Latency:** ~2.1 s/query for the two-stage retrieval stack; ~24× the paper's ColBERT; no p50/p95 shipped.
- **Budget status:** no formal budget; cost is a context-size comparison, not a token-metered study.

## 8. Limitations and boundaries

- 2,000 of 10,000 questions only; no separate dev/held-out split; candidate depth and architecture selected on the same subset.
- Paper baselines are on 10,000 questions; not a matched comparison; MRR/nDCG claims are explicitly avoided.
- Page encoding truncates the tail of 11.6% of pages; stock CE is below no CE; fine-tuned CE is decisive (+15.95pp R@5).
- End-to-end n=100, first 100 of the same subset; one Qwen4 model; arm B uses the selected retrieval configuration; not a held-out generalization estimate.
- Data licence: LEDGER questions, report text and qrels are not redistributed; see [LICENSE](../LICENSE).

## 9. Reproduction

```bash
python code/fetch.py
python code/build_pages.py
python code/rescore.py --runs results --queries ledger/work/queries.jsonl
python verify_results.py --queries ledger/work/queries.jsonl
```

- **Result artifact:** `results/metrics.json`, per-arm rankings, `results/e2e_pair.jsonl`
- **Verifier / CI:** `verify_results.py`
- **Claim register rows:** `LEDGER-RERANK-01`, `LEDGER-E2E-01`, `LEDGER-NEG-01`

## 10. Sign-off

- **Retrieval owner:** Ziyin Chen / 2027-01-01 (self-review)
- **Evaluation owner:** Ziyin Chen / 2027-01-01 (self-review)
- **Audit owner:** not independently assigned — no third-party sign-off
