# NOTICE

## Licensing summary

| Asset | License |
|---|---|
| Code (`data_pipeline/`, `eval/`, `scripts/`) | Apache-2.0 (see `LICENSE`) |
| Paper (`paper/`) | CC BY 4.0 |
| In-house test sets (`data/test_sets/`) | Research use only; see `DATA_LICENSE.md` |
| Grammar rules (`rules/grammar_rules.jsonl`) | Research use only; source categories in `DATA_LICENSE.md` |
| Third-party ZhuangBench items (`eval/results/ablation/zb_test_full_200.json`) | MIT, as released by the original authors; cite Zhang et al. (2024) |

## Third-party content

The in-house test sets contain short excerpts from publicly available Zhuang-language publications (newspapers, student essays, public news profiles). Copyright remains with the original authors/publishers. We do not claim copyright over these excerpts. They are included for non-commercial research reproducibility only.

The ZhuangBench 200-item test set is from Zhang et al., *Findings of ACL 2024* (https://aclanthology.org/2024.findings-acl.519/), released by its authors under the MIT license (https://github.com/luciusssss/ZhuangBench). We include it under those terms, retain the original attribution, and use it only so that the reported scores can be recomputed.

## Takedown

If you are a rights holder and believe that any material in this repository should not be public, please open an issue or contact the maintainers. If a specific item is reported by a rights holder, we will remove or replace **that item** within 7 business days. The rest of the repository stays public; the whole project is not taken down.

---

本文件说明仓库各部分的使用许可、第三方内容的归属，以及版权方的撤下渠道。英文版在上，中文版在下。

## 一、各部分许可（中文）

| 内容 | 许可 |
|---|---|
| 代码（`data_pipeline/`、`eval/`、`scripts/`） | Apache-2.0，见 `LICENSE` |
| 论文（`paper/`） | CC BY 4.0，可转载，需署名 |
| 自建测试集（`data/test_sets/`） | 仅限非商业研究使用，见 `DATA_LICENSE.md` |
| 语法规则（`rules/grammar_rules.jsonl`） | 仅限研究使用，出处类别见 `DATA_LICENSE.md` |
| ZhuangBench 200 题原文（`eval/results/ablation/zb_test_full_200.json`） | MIT（原作者发布时即为此协议），引用请引 Zhang et al. (2024) |

## 二、第三方内容

- 自建测试集取自公开出版的壮语材料（报纸、学生作文集、公开人物报道），仅保留评测所需的句级片段与人工参考译文。版权归原作者与出版方，我们不主张版权，仅用于非商业研究复现。
- ZhuangBench 200 题来自 Zhang et al., *Findings of ACL 2024*（https://aclanthology.org/2024.findings-acl.519/），原作者以 **MIT** 协议发布（https://github.com/luciusssss/ZhuangBench）。本仓库按该协议附带，保留原作者署名，仅用于让读者复算本文报告的分数。

## 三、撤下机制

如您是权利方，认为仓库中某条内容不应公开，请在本仓库提 issue。我们会在 **7 个工作日**内撤下或替换**被指出的那一条**，仓库其余内容继续公开；不会因单条争议下架整个项目。

## 附：第三方 MIT 许可全文位置

ZhuangBench 200 题测试集的 MIT 许可原文随测试集一同存放于
`eval/results/ablation/ZHUANGBENCH_LICENSE.txt`（Copyright (c) 2024 Chen ZHANG）。
