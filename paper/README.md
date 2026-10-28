# Paper — ZhuangLLM

**[中文](#中文版) | [English](#english-version)**

The paper is provided in both Chinese and English. The two versions are **paragraph-by-paragraph aligned and numerically identical**; every number can be reproduced from the scripts and data in this repository.

---

## 中文版

| 章节 | 文件 | 内容 |
|---|---|---|
| 第一章 引言 | [`zh/01_引言.md`](zh/01_引言.md) | 现状（人口规模与数字缺席）→ 为何难（三个前提缺两个）→ 思路（只判断不生成）→ 4 项贡献 → 四层意义 → 数据可得性 |
| 第二章 相关工作 | [`zh/02_相关工作.md`](zh/02_相关工作.md) | 四条线：极低资源 MT / 数据工程 / 评测陷阱 / 数据主权；含 2026 年语言技术新方向 |
| 第三章 数据工程 | [`zh/03_数据工程.md`](zh/03_数据工程.md) | 4,455 篇 → 149,224 条全链路，逐环节说明"AI 判断什么、不生成什么" |
| 第四章 训练与实验 | [`zh/04_训练与实验.md`](zh/04_训练与实验.md) | 11 轮续训配置与结果、ZhuangBench 主表、统计检验、**7 项失败实验**、§4.6.3 数值对照 |
| 第五章 讨论与局限 | [`zh/05_讨论与局限.md`](zh/05_讨论与局限.md) | 数据血缘、总体指标陷阱、RSI 定位、10 条局限、§5.7 语言现象观测 |
| 附录 B | [`zh/附录B_复算命令.md`](zh/附录B_复算命令.md) | 每个数字的复算命令与期望输出 |
| 参考文献 | [`zh/参考文献.md`](zh/参考文献.md) | 20 条学术 + 5 条事实来源 |

## English version

| Chapter | File | Content |
|---|---|---|
| 1 Introduction | [`en/01_introduction.md`](en/01_introduction.md) | Current state (population size vs digital absence) → why hard (two of three preconditions missing) → the approach (judgement-only, non-generative) → 4 contributions → four levels of significance → data availability |
| 2 Related Work | [`en/02_related_work.md`](en/02_related_work.md) | Four lines: XLR MT / data engineering / evaluation pitfalls / data sovereignty; includes 2026 language-technology directions |
| 3 Data Engineering | [`en/03_data_engineering.md`](en/03_data_engineering.md) | 4,455 documents → 149,224 instances, stage by stage: what the AI judges and what it never generates |
| 4 Training and Experiments | [`en/04_training_and_experiments.md`](en/04_training_and_experiments.md) | 11 incremental rounds, ZhuangBench main table, statistical tests, **7 negative experiments**, §4.6.3 numerical comparison |
| 5 Discussion and Limitations | [`en/05_discussion_and_limitations.md`](en/05_discussion_and_limitations.md) | Data provenance, aggregate-metric traps, RSI positioning, 10 limitations, §5.7 linguistic observations |
| Appendix B | [`en/appendix_b_reproduction.md`](en/appendix_b_reproduction.md) | Reproduction commands and expected outputs for every number |
| References | [`en/references.md`](en/references.md) | 20 academic + 5 factual sources |

---

## Notes on reading

- **Figures** referenced in Chapter 3 and Chapter 4 are in [`../figs/`](../figs/) — both vector PDF (for typesetting) and PNG (for preview).
- **Main results use a third-party public benchmark (ZhuangBench)**; the in-house test sets in [`../data/test_sets/`](../data/test_sets/) are used only for supplementary tables.
- **Terminology**: "no significant difference was detected" is used throughout instead of "equivalent", "on par", or "comparable". With 164 items the minimum detectable effect is 3.76–4.77 chrF, so smaller differences cannot be resolved by this sample.
- **Numbers**: every figure in the text traces back to [`../eval/results/zhuangbench_official.json`](../eval/results/zhuangbench_official.json) or to a command in Appendix B.

## Status

Both language versions are **first drafts** (2026-10-28). Known gaps are listed in Chapter 5 and in the top-level README. The most important open items:

1. Native-speaker human evaluation is **in progress** (Ref-Anchor-MQM); results pending.
2. No same-base un-fine-tuned control has been run.
3. Two ablations (alignment quality, distillation ratio) have not been run.
