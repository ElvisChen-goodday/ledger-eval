# G0–G5 Gap Audit — LEDGER retrieval and context (retrospective)

This is a self-audit against the [Financial RAG Evaluation & Audit Framework](https://github.com/ElvisChen-goodday/financial-rag-eval). It does not rerun a model, change a result, or claim third-party review.

| Gate | Status | Evidence in this repo | Gap / action |
|---|---|---|---|
| **G0 Contract** | **Partial — retrospective** | README/RESULTS state the exploratory claim and metric convention | No pre-run contract; no frozen decision rule. |
| **G1 Data & leakage** | **Partial — no held-out split** | Official LEDGER qrels; 2,000 of 10,000; 494 reports / 47,820 pages; alignment check 0 missing | No separate dev split: retrieval/depth/architecture choices were compared on the same 2,000 questions; no dataset hash or independent gold audit. |
| **G2 Retrieval ceiling** | **Pass with caveats** | Candidate recall `rel==2` 68.18% @30 and 92.31% @80; R@5 42.42%; both relevance thresholds | Candidate recall is reported; page truncation at 1,536 tokens affects 11.6% of pages; no all-gold-in-pool field. |
| **G3 Controlled A/B** | **Pass with caveats** | Six arms on the same 2,000; stock CE 21.15 < no CE 24.26; selected 42.42; e2e paired p=3.11e-4 | Retrieval arms lack paired p/CI and fixed/broken; configuration selection is post-selection; e2e n=100. |
| **G4 Generation & judge** | **Partial** | Deterministic ±1% / ±0.05% scoring; no LLM judge; 100 paired full-report vs top-5 cases | E2E n=100 first-100 subset; one Qwen4 model; no held-out generalization; no token accounting. |
| **G5 Release & audit** | **Partial** | `verify_results.py` 173 checks + CI; per-question rankings; negative results; limitations | CI without `--queries` skips qrels-dependent checks; no Evaluation Card/Claim Register at audit time; no independent sign-off or config hash. |

## Bottom line

- **Supported:** metric-convention analysis, candidate recall on the 2,000 subset, selected retrieval point estimate, stock-CE negative result, and the internal paired context-cost contrast.
- **Not supported:** a held-out 42.42 claim, an MRR claim, a 10,000-question match, or a general top-5-vs-full-report claim beyond the 100 paired questions.
- **Next:** write the pre-run contract; use a separate dev split before further tuning; in CI run qrels-dependent checks when labels are available or label the skip in the README.
