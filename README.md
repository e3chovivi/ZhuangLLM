# ZhuangLLM — Zhuang–Chinese Bilingual Translation with Automated Data Engineering

**[中文](#中文) | [English](#english)**

> A longitudinal practice record: can a usable translation model be built for a language with no native-speaker annotation team, no existing data pipeline, and no strong teacher model — using automation alone?

---

## 中文

### 这是什么

壮汉双向翻译的开源研究记录。核心问题：**一门既没有标注人力、也没有强教师的语言，能不能靠自动化管线做出可用的翻译模型？**

内容包括：完整数据工程链路、11 轮增量训练、**7 项失败实验**、自建测试集，以及论文五章（中文 + 英文）。

### 一句话结论

9B 模型在**中文→壮语**方向领先该档最强 plain 对照 **16.00–20.61 chrF 分**（三档难度均 p<0.001）；在**壮语→中文**方向与 DeepSeek、GLM 的差异落在噪声内（最小可检测效应 3.76–4.21 chrF，**未检出显著差异，不等于等价**）。

在 ZhuangBench 上，原论文 Table 1 的两个方向最高值为 16.4 / 31.9 BLEU；本工作在 200 题全量为 **32.20 / 47.06**，在更严格的 164 题下为 **28.95 / 46.06**。据检索（ACL Anthology + arXiv cs.CL，截至 2026-10），未见到该基准上报告绝对分数的其他公开工作。对照边界见论文 §4.6.3。

> 本文只做数值对照，**不使用"最强""SOTA""碾压"等评价性表述**——这类词隐含"已穷尽所有方案"，而本文并未穷尽。

### 快速开始

```bash
git clone https://github.com/e3chovivi/zhuangllm.git
cd zhuangllm

python3 -m pip install sacrebleu

# 查看自建测试集
head -1 data/test_sets/zhuangbench_ours_zw2zh_226.jsonl | python3 -m json.tool

# 复算 ZhuangBench 官方结果
python3 -c "import json;d=json.load(open('eval/results/zhuangbench_official.json',encoding='utf-8'));print(d['results']['zh2za']['clean'][0])"
```

### 仓库结构

```
├── README.md                  # 本文件（中英双语）
├── paper/
│   ├── zh/                    # 论文五章 + 附录 B + 参考文献（中文）
│   └── en/                    # Paper chapters 1–5 + Appendix B + References (English)
├── data/test_sets/            # 自建测试集：226 条壮→汉 + 100 条汉→壮
├── data_pipeline/             # 数据工程脚本（对齐 / 增强 / 排序）
├── docs/                      # 技术记录（7 份，中文）
├── eval/results/              # ZhuangBench 评测结果（机器可读）
├── rules/grammar_rules.jsonl  # 292 条壮汉语法规则
└── figs/                      # 论文配图（PDF 矢量 + PNG 预览）
```

### 数据说明

本文的数据由两部分构成：

- **项目自建语料**：由自动化管线在公开文本上构造出的结构化数据（对齐句对、带约束翻译、写作/续写、增强样本），属本文自有，随论文开放
- **公开文本材料**：来自公开可获取的网络文本、政府公开文件与公开出版词典；著作权归原权利人，本文**不再分发原文或其可还原的片段**，仅报告规模与统计量

**本仓库包含**：自建测试集、管线代码、语法规则库、评测结果、论文、配图。
**本仓库不包含**：原始语料、完整词典、149,224 条训练数据、模型权重。

### 自建测试集

| 文件 | 条数 | 方向 | 参考译文来源 |
|---|---:|---|---|
| `zhuangbench_ours_zw2zh_226.jsonl` | 226 | 壮→汉 | 人工中文参考（`ref_provenance: human`） |
| `zhuangbench_ours_zh2za_100.jsonl` | 100 | 汉→壮 | 人工壮语参考（`ref_provenance: human`） |

226 条已做子串级去污染（原始 263 条）。字段与已知缺口见 `data/test_sets/README.md`。

**使用限制**：仅限学术研究，不得用于商业用途。

### 我们主张什么、不主张什么

**主张**：
1. 一门极低资源语言上的完整自动化数据工程实例（含工程量与失败清单）
2. 在同一外部基准上给出微调路线的可达分数，并与免训练路线对照
3. **7 项失败实验**与 **6 个评测口径陷阱**，每条都有可复算的数字

**不主张**：
- ❌ 新范式（agentic data engineering 是已有概念）
- ❌ 新基准（ZhuangBench 由第三方发布）
- ❌ 新模型架构（Qwen3.5-9B + QLoRA）
- ❌ 原创词典/语料资源（均为公开材料整理）
- ❌ 实现了 RSI（递归自我改进）
- ❌ 优于某个具体方法（与 DiPMT++ 是路线对比，不是方法优劣）

### 已知缺口（如实列出）

| 项 | 状态 |
|---|---|
| 母语者人工评估 | **进行中**（Ref-Anchor-MQM 协议），结果待补 |
| 同基座未微调对照 | 未做——这是"数据起作用"的唯一直接证据 |
| 对齐质量 / 蒸馏占比消融 | 未做（需 2–3 次训练） |
| 去污染 n-gram 级敏感性 | 只做了双侧，未做更严格判据 |

### 引用

```bibtex
@misc{zhuangllm_2026,
  title  = {ZhuangLLM: Zhuang-Chinese Bilingual Translation with Automated Data Engineering},
  author = {Anonymous},
  year   = {2026},
  url    = {https://github.com/e3chovivi/zhuangllm}
}
```

### 许可

- 代码：见 `LICENSE`
- 数据与语料边界：见 `DATA_LICENSE.md`

---

## English

### What this is

An open research record on Zhuang–Chinese bidirectional translation. The core question: **can a usable translation model be built for a language that has neither an annotation workforce nor a strong teacher model — using an automated pipeline alone?**

It contains the full data-engineering pipeline, 11 incremental training rounds, **7 negative-result experiments**, in-house test sets, and the paper in five chapters (Chinese and English).

### One-sentence result

The 9B model leads the strongest plain-prompt baseline in that difficulty split by **16.00–20.61 chrF** on **Chinese→Zhuang** (p<0.001 on all three splits). On **Zhuang→Chinese**, differences against DeepSeek and GLM fall within noise (minimum detectable effect 3.76–4.21 chrF — **no significant difference was detected; this does not mean equivalence**).

On ZhuangBench, the highest figures in the original paper's Table 1 are 16.4 / 31.9 BLEU; this work reaches **32.20 / 47.06** on the full 200 items and **28.95 / 46.06** on the stricter 164-item subset. In our search (ACL Anthology + arXiv cs.CL, as of 2026-10) we found no other public work reporting absolute scores on this benchmark. Comparison boundaries are given in paper §4.6.3.

> This work performs numerical comparison only and **does not use evaluative terms such as "strongest", "state-of-the-art", or "dominates"** — such terms imply that all possible approaches have been exhausted, which this work does not claim.

### Quick start

```bash
git clone https://github.com/e3chovivi/zhuangllm.git
cd zhuangllm

python3 -m pip install sacrebleu

# Inspect the in-house test set
head -1 data/test_sets/zhuangbench_ours_zw2zh_226.jsonl | python3 -m json.tool

# Read the ZhuangBench results
python3 -c "import json;d=json.load(open('eval/results/zhuangbench_official.json',encoding='utf-8'));print(d['results']['zh2za']['clean'][0])"
```

### Repository layout

```
├── README.md                  # This file (bilingual)
├── paper/
│   ├── zh/                    # 论文五章 + 附录 B + 参考文献（Chinese）
│   └── en/                    # Paper chapters 1–5 + Appendix B + References (English)
├── data/test_sets/            # In-house test sets: 226 za→zh + 100 zh→za
├── data_pipeline/             # Data-engineering scripts (alignment / augmentation / ordering)
├── docs/                      # Technical notes (7 files, Chinese)
├── eval/results/              # ZhuangBench evaluation results (machine-readable)
├── rules/grammar_rules.jsonl  # 292 Zhuang–Chinese grammar rules
└── figs/                      # Paper figures (vector PDF + PNG preview)
```

### Data statement

The data used here consist of two parts:

- **Project-constructed corpora**: structured data (aligned sentence pairs, constrained-translation instances, writing/continuation samples, augmented items) generated by the automated pipeline over public text. This part is our own and is released with the paper.
- **Public text materials**: taken from publicly accessible web text, public government documents, and publicly published dictionaries; copyright remains with the original rights holders. This work does **not** redistribute the source text or any reducible excerpt of it, and reports only scale and statistics.

**Included**: in-house test sets, pipeline code, grammar rule base, evaluation results, the paper, and figures.
**Not included**: the raw corpus, full dictionaries, the 149,224 training instances, and model weights.

### In-house test sets

| File | Items | Direction | Reference provenance |
|---|---:|---|---|
| `zhuangbench_ours_zw2zh_226.jsonl` | 226 | Zhuang→Chinese | Human Chinese reference (`ref_provenance: human`) |
| `zhuangbench_ours_zh2za_100.jsonl` | 100 | Chinese→Zhuang | Human Zhuang reference (`ref_provenance: human`) |

The 226 items have undergone substring-level decontamination (from an original 263). Fields and known gaps are documented in `data/test_sets/README.md`.

**Usage restriction**: academic research only; not for commercial use.

### What we claim and do not claim

**We claim**:
1. A complete automated data-engineering instance on an extremely low-resource language, including the engineering effort and a full failure list
2. Scores reachable by the fine-tuning route on one external benchmark, compared against the training-free route
3. **7 negative-result experiments** and **6 evaluation pitfalls**, each with reproducible numbers

**We do not claim**:
- ❌ A new paradigm (agentic data engineering is an existing concept)
- ❌ A new benchmark (ZhuangBench is released by a third party)
- ❌ A new model architecture (Qwen3.5-9B + QLoRA)
- ❌ Original dictionary or corpus resources (all assembled from public materials)
- ❌ That recursive self-improvement (RSI) was achieved
- ❌ Superiority over any specific method (the DiPMT++ comparison is between routes, not a claim of method superiority)

### Known gaps (stated honestly)

| Item | Status |
|---|---|
| Native-speaker human evaluation | **In progress** (Ref-Anchor-MQM protocol); results pending |
| Same-base un-fine-tuned control | Not done — this is the only direct evidence that the data is doing the work |
| Alignment-quality / distillation-ratio ablations | Not done (each requires 2–3 training runs) |
| n-gram-level decontamination sensitivity | Only the two-sided criterion was run |

### Citation

```bibtex
@misc{zhuangllm_2026,
  title  = {ZhuangLLM: Zhuang-Chinese Bilingual Translation with Automated Data Engineering},
  author = {Anonymous},
  year   = {2026},
  url    = {https://github.com/e3chovivi/zhuangllm}
}
```

### License

- Code: see `LICENSE`
- Data and corpus boundaries: see `DATA_LICENSE.md`
