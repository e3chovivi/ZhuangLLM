# 发布范围与数据说明

本文件说明公开仓库与论文所用完整数据集之间的差异，便于读者复算时对齐口径。

## 1. 测试集公开发布范围

| 公开文件 | 论文完整集 | 公开条数 | 撤下条目 | 原因 |
|---|---:|---:|---|---|
| `data/test_sets/zhuangbench_ours_zw2zh_226.jsonl` | 226 | 222 | `clean_zw2zy_0269`、`clean_zw2zy_0271`、`clean_zw2zy_0273`、`clean_zw2zy_0274` | 含真实姓名或可识别个人经历 |
| `data/test_sets/zhuangbench_ours_zh2za_100.jsonl` | 100 | 98 | `zy2zw_032`、`zy2zw_066` | 同一人物稿的反方向版本，含可识别个人经历 |

- 论文副表分数在完整集（226 / 100）上计算；公开版少 6 条，直接复算会有极小差异。
- `eval/results/selfbuilt/` 中的预测文件只含 `id / task / output`；同目录下的 `test_zw2zy_clean_v2.jsonl` 与 `eval_zy2zw_100.jsonl` 为公开测试集原文（与 `data/test_sets/` 同一份），不是预测文件。
- 其余条目为公开出版物中的人工译文；正文可能提及作者、学校或地名，使用方应自行确认再分发与引用边界。

## 2. 公开集重算

公开版 98 / 222 与完整集 226 / 100 的分数差异 ≤0.2 chrF：

| 模型 / 方向 | 完整集 226 / 100 | 公开集 222 / 98 |
|---|---|---|
| v10 壮→中 | 33.35 / 28.87 | 33.15 / 28.69 |
| v10 中→壮 | 21.84 / 55.09 | 21.74 / 55.03 |
| 70K 壮→中 | 33.88 / 29.23 | 33.70 / 29.07 |
| 70K 中→壮 | 24.33 / 57.61 | 24.27 / 57.58 |

（BLEU / chrF；sacrebleu 2.6，中文 tokenize=zh，壮文 tokenize=13a。）

## 3. 语言版本

- 中文稿为 canonical：`paper/full/论文_中文全稿_2026-11-03.md`。
- 英文稿 `paper/full/论文_英文全稿_2026-11-03.md` 为工作译稿，章节结构与部分数字尚未与中文稿完全同步；两者不一致时以中文稿为准。

## 4. 复现路径

- 主表（ZhuangBench 164 题）：`eval/ablation_scripts/score_arm.py` + `eval/results/ablation/zb_test_full_200.json` + `clean_ids_164.json`。
- 5K / 20K / 70K 数据规模曲线：解压 `eval/results/ablation/scale_*_pred.tar.gz` 后用同一脚本评分。
- 自建测试集：`eval/selfbuilt_scripts/score_selfbuilt_local.py` + `eval/results/selfbuilt/selfbuilt_results.tar.gz`。
- 论文附录 B 的一键校验链运行于论文实验工作区；公开仓库提供可移植的评分脚本与预测文件，两者结果一致。

## 5. 已知未完成项

- 同基座 Qwen3.5-9B 零样本对照仅有非正式观察（同 prompt 下 BLUE 接近 0），未做全量正式评测，也未随仓库发布该次预测文件；公开基线中与基座同族的 Qwen3.8-flash 已给出逐句输出与分数，可作为参照。
- 同数据量随机采样对照组。
- 100K / 140K 单次训练。
- 无词典臂的干净重跑。
- 母语者人工评估（Ref-Anchor-MQM）；自动指标不等同于母语者质量判断。
- 多重比较的 Bonferroni / FDR 校正（论文已披露未校正）。
