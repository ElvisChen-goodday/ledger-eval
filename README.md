# LEDGER 页级检索评测：两段式 ColBERT → Cross-Encoder

在 [LEDGER](https://github.com/artefactory/LEDGER)（arXiv 2606.13100，4,999 份年报的长上下文检索/抽取基准）的 eval 集上，评测一套"稠密+词法召回 → 交叉编码器精排"的检索栈，并回答三个问题：

1. 论文的 Recall@k 到底按什么口径算？
2. 通用 reranker 直接拿来用行不行？
3. 只喂检索出的 5 页，比喂整份报告损失多少？

**一句话结论：** 按能复现论文的口径（主源页 rel==2），我们的最优配置在 R@1/R@3/R@5/MRR 四项上全部超过论文最好的基线；**微调过的 reranker 是决定性因素（+15.95pp R@5），未微调的通用 reranker 比不用还差**；端到端只喂 5 页比整份报告低 19pp。

---

## 主结果（2,000 题，rel==2 = 论文口径）

| 配置 | R@1 | R@3 | R@5 | MRR | nDCG@5 | hit@5 |
|---|---|---|---|---|---|---|
| 融合后直出（无 CE） | 9.01 | 18.06 | 24.26 | 28.47 | 18.85 | 40.05 |
| + CE 基座（未微调） | 6.39 | 14.77 | 21.15 | 26.66 | 17.04 | 38.55 |
| + CE 微调（候选30） | 13.80 | 28.24 | 37.10 | 40.77 | 29.38 | 56.65 |
| + CE 微调（候选80） | 15.29 | 32.03 | 41.45 | 44.95 | 32.89 | 62.80 |
| ColBERT 纯 | 12.48 | 27.06 | 36.87 | 39.86 | 28.32 | 57.95 |
| **ColBERT → CE(30)** | **16.55** | **32.93** | **42.42** | **47.78** | **34.11** | **65.55** |
| *论文 ColBERT（10,000 题）* | *12.9* | *27.9* | *37.0* | *47.5* | *33.3* | — |

## 三个发现

**① 论文的 Recall@k 是对「主源页」算的。** 自己实现 GTE-ModernColBERT 后，按 rel==2 得分 12.48 / 27.06 / 36.87，与论文 12.9 / 27.9 / 37.0 三个点同时吻合（<1pp）；按 rel>=1 则全对不上。同一批预测，两种口径差约 12pp —— 足以把"领先 5pp"读成"落后 7pp"。

**② 未微调的 reranker 是负收益。** 直接用 `Qwen3-Reranker-0.6B`：R@5 21.15，比不用 CE（24.26）还低。微调后（训练数据全部来自另一个基准 FinLongDocQA）升到 37.10，**+15.95pp**。通用 reranker 会按语义相关性重排，把数值密集的页压下去。

**③ 只喂 5 页要付 19pp。** 同一模型（Qwen4-35B）同一 prompt：整份报告（≈110k token）±1% 正确率 **90.0%**，我们检索的 top-5（≈6.2k token）**71.0%**。拆开看：主源页在 top-5 时仍差 10.2pp（页找对了、但 5 页不够），没找对时差 27.5pp。错误形态也变了——B 臂"选错行/年"占 23%，A 臂仅 7%。

## 仓库内容

```
code/      抓数、切页、编码、检索、判分、诊断（15 个脚本）
results/   各臂的排序结果（无基准标注）+ e2e 配对结果 + metrics.json
samples/   中间产物的字段结构
RESULTS.md 完整报告（含所有消融、负面结果、复现命令）
```

**本仓库不分发 LEDGER 的题目与标注**（受其许可约束）。`results/*.jsonl` 只含我们产出的排序（`query_id` + `rank`），配合官方标注即可逐题复算，见下。

## 复现

```bash
pip install -r requirements.txt        # transformers / rank_bm25 / pylate / huggingface_hub / pyarrow

# 1) 拉数据：494 份报告 + 10,000 条 query 与 qrels（不含报告正文那几列，5.8 秒）
python code/fetch.py
python code/build_pages.py             # .mmd -> 页级 jsonl，并自检 qrels 对齐（应 0 缺失）

# 2) 稠密索引 + 检索
python code/run_retrieval.py encode 1536
python code/run_retrieval.py search 2000 ce=1 celimit=2000 cand=80 \
        vec=pages_vec_1536.npy tag=_v1536ce80

# 3) ColBERT 两段式
python code/encode_colbert.py          # 47,820 页 / 35.5M token / 9.09 GB / 约 20 分钟
python code/search_colbert.py 2000 ce=1 cand=30 tag=_cbce

# 4) 重算所有指标（只读排序 + 官方标注，不跑任何模型）
python code/rescore.py --runs results --queries <你的 qrels 文件>
```

`rescore.py` 就是产出 `results/metrics.json` 的那支脚本——**仓库里的每个数字都可以这样重新算出来**，不存在手填值。

### 准备官方标注

```python
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq, json
fs = HfFileSystem()
cols = ["query_id", "query_text", "answer_value", "company_name", "kpi", "ticker",
        "year", "exchange", "industry", "source", "tag", "qrels"]
with fs.open("datasets/artefactory/ledger-long-context-KPI-QA/eval/data-00000-of-00010.parquet", "rb") as f:
    t = pq.ParquetFile(f).read(columns=cols)      # 十个分片依次读取；勿用 eval/data.parquet（旧 schema，无 qrels）
with open("ledger_queries.jsonl", "w", encoding="utf-8") as g:
    for r in t.to_pylist():
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
```

## 局限

- 只有 **2,000 / 10,000 题**（子集代表性已验证：无 CE 臂 15.37 vs 全量 15.39）。
- MRR 与论文未能完全对齐（论文 47.5 既不在我们 rel==2 的 44.95，也不在 rel>=1 的 50.50 上）→ **MRR 不作强结论**。
- 延迟：两段式约 2.1 秒/题，是论文 ColBERT（87ms、4 卡）的约 24 倍；ColBERT 索引 9.09 GB。
- 端到端配对实验仅 100 题、单一模型（Qwen4-35B）。
- LEDGER 不含计算题（题干含计算类词 1.3%、需组合两个行项 0.2%），与 FinLongDocQA 那类"100% 需算式"的基准不可互相换算。

## 许可

代码 MIT（见 `LICENSE`）。LEDGER 数据集、报告正文与标注归原作者（Artefact / NTU 等），本仓库不包含其数据。
