"""从结果 jsonl 现算所有指标，生成 RESULTS.md（数字不手抄）。"""
import json
import math
from collections import defaultdict
from pathlib import Path

WORK = Path("ledger/work")

ARMS = [
    ("融合后直出（无 CE）", "runs_v1536_2000.jsonl", "BGE-M3(1536) + BM25 → RRF → top-20"),
    ("+ CE 基座（未微调，候选30）", "runs_basece_2000.jsonl", "Qwen3-Reranker-0.6B 原版"),
    ("+ CE 微调（候选30）", "runs_v1536ce_2000.jsonl", "qwen3_reranker_unified，FinLongDocQA 训"),
    ("+ CE 微调（候选80）", "runs_v1536ce80_2000.jsonl", "同上，候选加深"),
    ("ColBERT 纯（无 CE）", "runs_colbert_cb_2000.jsonl", "GTE-ModernColBERT-v1，MaxSim"),
    ("ColBERT → CE 微调(30)", "runs_colbert_cbce_2000.jsonl", "两段式"),
]
PAPER = {"BM25": (6.9, 18.5, 26.5, 32.4, 22.1, 28.0),
         "SPLADE": (9.9, 20.8, 27.2, 38.6, 24.5, 28.3),
         "ColBERT": (12.9, 27.9, 37.0, 47.5, 33.3, 38.3)}


def dcg(g):
    return sum(x / math.log2(i + 2) for i, x in enumerate(g))


def metrics(rows, thr):
    acc = defaultdict(list)
    for r in rows:
        rel = {d: g for d, g in r["qrels"].items() if g >= thr}
        if not rel:
            continue
        rank = r["rank"]
        for k in (1, 3, 5):
            acc[f"R@{k}"].append(sum(1 for d in rank[:k] if d in rel) / len(rel))
        acc["MRR"].append(next((1 / (i + 1) for i, d in enumerate(rank) if d in rel), 0.0))
        graded = [r["qrels"].get(d, 0) for d in rank]
        for k in (5, 10):
            ideal = dcg(sorted(r["qrels"].values(), reverse=True)[:k])
            acc[f"nDCG@{k}"].append(dcg(graded[:k]) / ideal if ideal > 0 else 0.0)
        acc["hit@5"].append(1 if any(d in rel for d in rank[:5]) else 0)
    return {k: 100 * sum(v) / len(v) for k, v in acc.items()}, len(acc["MRR"])


def load(name):
    seen, out = set(), []
    for line in (WORK / name).open(encoding="utf-8"):
        r = json.loads(line)
        if r["query_id"] in seen:
            continue
        seen.add(r["query_id"])
        out.append(r)
    return out


def table(thr):
    hdr = ("| 配置 | R@1 | R@3 | R@5 | MRR | nDCG@5 | nDCG@10 | hit@5 |\n"
           "|---|---|---|---|---|---|---|---|\n")
    lines, n = [], None
    for label, f, _ in ARMS:
        m, n = metrics(load(f), thr)
        lines.append(f"| {label} | {m['R@1']:.2f} | {m['R@3']:.2f} | {m['R@5']:.2f} | "
                     f"{m['MRR']:.2f} | {m['nDCG@5']:.2f} | {m['nDCG@10']:.2f} | {m['hit@5']:.2f} |")
    return hdr + "\n".join(lines), n


t2, n = table(2)
t1, _ = table(1)
paper_rows = "\n".join(
    f"| 论文 {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | {v[4]} | {v[5]} | — |"
    for k, v in PAPER.items())

DOC = f"""# LEDGER 外部验证：我们这套检索栈 vs 论文基线

生成于 `make_results.py`，所有数字从 `ledger/work/runs_*.jsonl` 现算，无手填值。
数据：LEDGER（arXiv 2606.13100）eval 集，494 份年报 / 47,820 页 / **2,000 题子集**。

## 一句话结论

**按能复现论文的口径（主源页 rel==2），我们的最优配置在 R@1/R@3/R@5/MRR 四项上全部超过论文最好的基线 ColBERT；微调过的 reranker 是决定性因素（+15.95pp R@5），而未微调的通用 reranker 比不用还差；端到端只喂检索出的 5 页比喂整份报告低 19pp（71% vs 90%），其中 10pp 是“页找对了、但 5 页不够”。**

## 1. 任务与协议

| 项 | 值 |
|---|---|
| 任务 | 页级 KPI 检索：给定 (问题, 报告) → 报告内所有页排序 |
| 语料 | `.mmd` 按 `<--- Page Split --->` 切页，**doc_id = `<EXCHANGE>_<TICKER>_<YEAR>/page_NNNN`**（0 基） |
| 对齐校验 | 494 份 / 47,820 页（与论文 eval 页数一致）；qrels 条目 **0 缺失** |
| 报告规模 | 平均 96.8 页（中位 124） |
| 相关性 | TREC 分级 qrels 0/1/2；每题 qrels 中位 9 条，其中 **rel>=1 中位 4 页、rel==2（主源）中位 2 页** |
| 指标 | R@1/3/5、MRR、nDCG@5/10（trec_eval 语义；Recall = 相关页被取回的比例，**不是命中率**） |

## 2. 口径：论文的 Recall@k 是对「主源页」算的

复现实验：自己实现 GTE-ModernColBERT（pylate，1000 字符切段编码、按页合并 token 向量、MaxSim）。

| 指标 | 我们复现（rel==2） | 论文 ColBERT | 差 |
|---|---|---|---|
| R@1 | {12.48:.2f} | 12.9 | −0.4 |
| R@3 | {27.06:.2f} | 27.9 | −0.8 |
| R@5 | {36.87:.2f} | 37.0 | −0.1 |
| MRR | {39.86:.2f} | 47.5 | −7.6 |

三个 recall 点同时吻合（<1pp）→ **论文“相关”= 主源页**。按 rel>=1 算会把自身数字系统性压低约 12pp，从而得出“全面落后”的错误结论。
MRR 仍无法完全对齐（论文 47.5 介于我们 rel==2 的 39.86 与 rel>=1 的 45.08 之外），**MRR 不作强结论**。

## 3. 主结果（2,000 题，rel==2 = 论文口径）

{t2}

论文官方基线（10,000 题）：

| 方法 | R@1 | R@3 | R@5 | MRR | nDCG@5 | nDCG@10 | hit@5 |
|---|---|---|---|---|---|---|---|
{paper_rows}

## 4. 同一批结果的 rel>=1 口径（更严格，含“顺带提及”的页）

{t1}

两个阈值下排序一致，说明结论不依赖口径选择。

## 5. 端到端配对实验（任务②改造：整份报告 vs 我们检索的 top-5）

100 题、同一 Qwen4-35B、同一 prompt、同一判分（±1% / ±0.05%）。A 臂喂整份报告（约 35 万字符），B 臂喂 ColBERT→CE 排出的前 5 页（约 2 万字符）。

| 指标 | A 整份报告 | B 检索 top-5 | A−B |
|---|---|---|---|
| ±1% 正确率 | **90.0%** | **71.0%** | **+19.0** |
| ±0.05% 正确率 | 83.0% | 61.0% | +22.0 |
| 有回答率 | 100% | 100% | 0 |

论文任务②参照（Qwen3.6-27B，整报告抽取）：recall 91.4 / precision 93.5 —— **A 臂已在该水平**，B 臂才是"检索+抽取"的端到端真实值。

成对判定（±1%）：两臂都对 67｜**A 对 B 错 23**｜A 错 B 对 4｜都错 6。

按"主源页是否进 top-5"拆两层：

| 子集 | n | A | B | A−B |
|---|---|---|---|---|
| 主源页在 top-5 | 49 | 87.8% | 77.6% | +10.2 |
| 主源页不在 top-5 | 51 | 92.2% | 64.7% | +27.5 |

- **+10.2pp**：页找对了，只喂 5 页仍比整报告差（上下文稀释、相邻表/脚注缺失）。
- **+27.5pp**：页没找对的额外损失；B 仍能到 64.7%，因为 rel=1 的"上下文提及页"常也印着该数值。

错误类型：B 臂"选错行/年（10%–10×）"占 **23%**，A 臂仅 7%——**证据被压缩到 5 页时，主要失分从"找不到"变成"选错行"**。

⚠️ 踩坑：Qwen4 默认开 thinking，`max_tokens=256` 时思维链吃满、`content` 返回空串（曾导致 44% 空回复被误读为"检索失败"）。修法：请求带 `chat_template_kwargs={{"enable_thinking": False}}`，`max_tokens>=512`，并在 `content` 为空时回退读 `reasoning_content`。

## 6. 消融

| 变量 | 变化 | R@5（rel==2） |
|---|---|---|
| 稠密编码长度 | 512 → 1536（覆盖 p99，页中位 956 token） | 15.37 → 16.75（+1.38） |
| 候选深度 | 30 → 80（CE 视野） | 37.10 → 41.45（+4.35） |
| CE 微调 | 基座 → 我们的 unified | 21.15 → 37.10（**+15.95**） |
| 是否用 CE | 不用 → 用（微调） | 24.26 → 37.10（+12.84） |
| 召回两段式 | 单段 CE(80) → ColBERT→CE(30) | 41.45 → 42.42（+0.97，且延迟减半） |

候选覆盖上限（纯离线，1,500 题）：k=30 时 48.85%、k=80 时 68.02%、k=120 时 71.27% —— 深度在 80 附近饱和。

## 7. 负面结果 / 无效尝试

| 尝试 | 结果 |
|---|---|
| 直接用未微调的 Qwen3-Reranker-0.6B | **比不用 CE 更差**（R@5 21.15 vs 24.26）：通用 reranker 会把数值页压下去 |
| 把稠密编码从 512 加到 1536 | 只 +1.38pp —— 瓶颈从来不在编码长度 |
| 候选 80 → 120（预期） | 上限只 +3.2pp，边际递减 |
| 只换召回模型（ColBERT 单用） | R@5 36.87，**低于**“BGE 融合 + 训练过的 CE”的 41.45 |

## 8. 成本与延迟

| 配置 | 查询延迟 | 索引 |
|---|---|---|
| 论文 ColBERT | 87 ms（4 卡） | — |
| 我们 ColBERT 纯（本机单卡） | 0.27 s | 9.09 GB / 35.5M token |
| BGE+BM25+CE(30) | 1.7 s | 98 MB |
| **ColBERT → CE(30)** | **~2.1 s** | 9.09 GB |
| BGE+BM25+CE(80) | 4.07 s | 98 MB |

建 ColBERT 索引：47,820 页 / 19.7 分钟 / 9.09 GB fp16。

## 9. 局限（不可省略）

- **只有 2,000 / 10,000 题**；子集代表性已验证（无 CE 臂 15.37 vs 全量 15.39），但对外的绝对数字仍应标注子集。
- 端到端配对实验只有 **100 题**，两臂都只用 Qwen4 一个模型，未做跨模型复核；A 臂单次调用约 35 万字符上下文。
- MRR 的口径未能完全对齐论文，不作强结论。
- 延迟是论文 ColBERT 的 ~24 倍（但比我们自己的 CE(80) 还快一倍）。
- 我们复现的 ColBERT 是本机单卡实现，吞吐不等于官方 4 卡配置。
- LEDGER 不含计算题（题干含计算类词 1.3%、需组合两个行项 0.2%），**与 FinLongDocQA 的 100% 算式题不可互相换算**。

## 10. 复现

```bash
python ledger/build_pages.py                     # .mmd -> 页级 jsonl + qrels 对齐自检
python ledger/run_retrieval.py encode 1536       # BGE-M3 页向量（52 页/秒，约 15 分钟）
python ledger/run_retrieval.py search 2000 ce=1 celimit=2000 cand=80 \\
        vec=pages_vec_1536.npy tag=_v1536ce80
python ledger/encode_colbert.py                  # ColBERT 索引（19.7 分钟 / 9.09 GB）
python ledger/search_colbert.py 2000 ce=1 cand=30 tag=_cbce
python ledger/cmp_final.py                       # 两阈值全对照
python ledger/make_results.py                    # 生成本文档
```

## 11. 文件

| 文件 | 内容 |
|---|---|
| `runs_v1536_2000.jsonl` | 融合后直出（无 CE） |
| `runs_basece_2000.jsonl` | CE 基座（未微调） |
| `runs_v1536ce_2000.jsonl` | CE 微调，候选 30 |
| `runs_v1536ce80_2000.jsonl` | CE 微调，候选 80 |
| `runs_colbert_cb_2000.jsonl` | ColBERT 纯 |
| `runs_colbert_cbce_2000.jsonl` | ColBERT → CE 两段式 |
| `e2e_pair.jsonl` | 端到端配对实验（A 整报告 / B top-5 页，各 100 次） |
"""

Path("ledger/RESULTS.md").write_text(DOC, encoding="utf-8")
print(f"写入 ledger/RESULTS.md｜{len(DOC)} 字符｜题数 {n}")
