# 附录 B：复算命令（每个数字的出处）

> 本附录给出论文正文中每个关键数字的复算方式。所有命令在项目根目录执行，依赖 `python3` + `sacrebleu`（≥2.6）。
> 任何一条命令的输出与正文不符，都说明数据或脚本被改动过，应先查清再引用。

> **复算范围说明**：本附录的命令针对构建本论文所用的完整工作区（含未公开语料与内部脚本），用于说明每个数字的计算口径；公开仓库中可直接运行的是 §B.10 的评分脚本与预测文件。

---

## B.1 环境

```bash
python3 -m pip install sacrebleu openpyxl   # 评测与词典读取
# 若系统 Python 受 PEP 668 管理，用 venv：
python3 -m venv .venv && .venv/bin/pip install sacrebleu openpyxl
```

**数据位置**：`train_data/`（149,224 条，4 个任务目录）、`workspace/zb_test_full_200.json`（ZhuangBench 200 题）、`workspace/zb_v10/`、`zb_plain/`、`zb_final/`（各模型预测）。

---

## B.2 语料与数据规模

| 正文数字 | 含义 | 复算命令 |
|---|---|---|
| 4,455 篇 / 2,502 万字 | 清洗后语料规模 | `find *清洗结果 -name "*.md" \| wc -l` → 4455；遍历累加 `len(text)` → 25,020,143 |
| 3,411 / 656 / 388 | 三类篇数 | `ls *清洗结果/纯壮语/*.md \| wc -l` 等 |
| 149,224 | 训练数据条数 | `cat train_data/*/*.jsonl \| wc -l` |
| 114 | 同义/反义增强 | `cat train_data/augment/*.jsonl \| wc -l`（同义 111 + 反义 3） |
| 149,338 | 含增强合计 | 149,224 + 114 |
| 79.3% | 无模型参与样本占比 | `(149224 − 30882) / 149224` = 118,342 / 149,224 = 79.3% |
| 89.7% | 全池人类答案占比 | `(149224 − 15441) / 149224` = 133,783 / 149,224 = 89.7% |
| 10.3% | 全池模型生成答案占比 | `15441 / 149224` = 10.3% |
| 20.7% | 含模型参与的数据占比（文件层面） | 30,882 / 149,224；其中**答案由模型生成**的是 15,441 条（10.3%），另一半答案是人类壮语原文 |
| 9.26% | **模型生成答案**在训练采样中的占比（仅 ZW2ZY 半侧） | 7,000 / 75,606（见 `_build_train_mix.py` 产物 `train_data/mix/train_mix_v1.jsonl`）。注：两个蒸馏文件合计 14,000 / 75,606 = **18.5%**，其中另一半（ZY2ZW）的答案是人类壮语原文，不计入"模型生成" |
| 213 / 约 27,900 | 脚本数 / 行数 | `find . -name "*.py" -not -path "./figs/*" -not -path "./复核备份*" -not -path "./备份_*" -not -path "./figs/*" -not -path "./复核_*.py" | wc -l` → 213；同上 `-exec cat {} + | wc -l` → 27,900。注：统计口径排除备份与复核脚本；写稿时点为 205 / 26,967。 |
| 23,968 / 52,383 | 进入训练的壮汉 / 汉壮词典条数 | `wc -l train_data/01_词典/dict_ZW2ZY.jsonl train_data/01_词典/dict_ZY2ZW.jsonl` |

---

## B.3 去污染（论文 §3.6 / 图 2）

```bash
cd <repo_root>
python3 scripts/eval_zhuangbench.py | head -12
```

期望输出：

```
  壮语侧去污染剔除 36 条 → 主表 164 条
  中文侧去污染剔除 57 条
  任一侧命中（严格口径）65 条 → 双侧干净 135 条
  easy: za 侧 36/75   zh 侧 56/75   任一侧 64/75
  medium: za 侧 0/60   zh 侧 1/60   任一侧 1/60
  hard: za 侧 0/65   zh 侧 0/65   任一侧 0/65
```

判据：测试句（壮语侧或中文侧）去标点小写后，若作为子串出现在 `train_data/` 任一训练文本中即判污染。

**可选**：看纯实现（不依赖 sacrebleu）

```python
import json, re, glob
def clean(s): return re.sub(r"[^\u4e00-\u9fffA-Za-z]", "", s or "").lower()
blob = "\n".join(clean(m.get("content",""))
                 for p in glob.glob("train_data/**/*.jsonl", recursive=True)
                 for line in open(p, encoding="utf-8")
                 for m in json.loads(line).get("conversations", []))
T = json.load(open("workspace/zb_test_full_200.json", encoding="utf-8"))
print("za:", sum(1 for r in T if clean(r["za"]) in blob))   # 36
print("zh:", sum(1 for r in T if clean(r["zh"]) in blob))   # 57
```

---

## B.4 主表指标（论文 §4.3 / 图 3）

```bash
python3 scripts/eval_zhuangbench.py
```

期望（164 题干净子集、plain 条件、语料级 corpus chrF / BLEU）：

| 方向 | 模型 | chrF | BLEU |
|---|---|---:|---:|
| 壮→中 | v10 | 40.03 | 46.06 |
| 壮→中 | DeepSeek-v4-flash | 40.50 | 45.89 |
| 壮→中 | GLM-5.3-flash | 40.45 | 42.65 |
| 中→壮 | v10 | 60.17 | 28.95 |
| 中→壮 | DeepSeek-v4-flash | 35.66 | 10.82 |
| 中→壮 | GLM-5.3-flash | 40.65 | 9.52 |

**分词口径**：中文输出 `tokenize=zh`，壮文输出 `tokenize=13a`。**用错会崩**——壮语侧用 13a 得 28.95，用 zh 得 28.22，用 none 得 23.37。

---

## B.5 统计检验（论文 §4.3 / 图 3）

```bash
python3 scripts/eval_zhuangbench.py | sed -n '/配对 bootstrap/,/敏感性分析/p'
```

三组期望值，分别对应论文中的三种口径：

| 口径 | v10 − DeepSeek（壮→中） | v10 − GLM（中→壮） |
|---|---|---|
| **句级 chrF 均值**（配对 bootstrap 10,000 次，seed=42） | +0.19 [−2.44, +2.81] p=0.886 | — |
| **语料级 corpus chrF**（重采样后重算 corpus，2,000 次） | −0.47 [−2.81, +2.01] p=0.696 | +19.68 [+16.64, +22.49] p<0.001 |
| 分难度（句级均值，每档 vs 该档 plain 基线中得分最高者） | easy +6.16 [−1.54,+13.69] p=0.105；medium −3.53 [−7.23,+0.23] p=0.069；hard −1.79 [−5.39,+1.68] p=0.314 | medium +20.61 [+17.45,+24.05]；hard +19.81 [+16.03,+23.56]；easy +16.00 [+12.14,+20.01]，均 p<0.001 |

**为什么有两种口径**：主表读数是语料级（全体 n-gram 汇总），逐句均值的 bootstrap 是另一种估计量，**符号可能相反**（本例 40.03 < 40.50 但句级均值差 +0.19）。论文同时给出两者，读者才能把主表与检验对上。

**MDE**：3.76–4.77 chrF（随对比对象而变；80% power, α=.05 双尾）。

完整机器可读复算结果见 `recompute/bootstrap_2026-11-11.json`（基于 164 题壮语侧干净子集；句级配对 chrF，10,000 次重采样，seed=42）。

---

## B.6 敏感性分析（论文 3.6.1 / §5.5.3）

```bash
python3 scripts/eval_zhuangbench.py | sed -n '/敏感性分析/,/结果:/p'
```

期望（双侧去污染 135 题）：

| 方向 | 对比 | 差值 | 95% CI | p |
|---|---|---:|---|---:|
| 壮→中 | v10 − DeepSeek plain | −0.93 | [−3.49, +1.70] | 0.508 |
| 壮→中 | v10 − DeepSeek strict | −2.64 | [−5.25, +0.02] | 0.052 |
| 中→壮 | v10 − DeepSeek plain | +24.70 | [+20.94, +28.54] | <0.001 |
| 中→壮 | v10 − DeepSeek strict | +20.02 | [+17.22, +23.07] | <0.001 |

结论：换判据后**方向与显著性不变**。

---

## B.7 分类消融（论文 §4.5.1 / §5.2）

```bash
python3 scripts/ablation_classification.py
```

期望：朴素规则（整体 CJK 占比）总体一致率 **84.0%**、互译类召回 **0.0%（0/89）**；结构判据总体 **75.7%**、互译类召回 **96.6%（86/89）**、F1 **54.1**、precision **37.6%**。

`random.seed(2026)`，按路径排序保证可复现。

---

## B.8 一键校验（含以上全部）

```bash
bash check.sh    # 退出码 0 = 通过；1 = 有告警；2 = 严重不一致
```

五道关卡：

| 关卡 | 检查内容 |
|---|---|
| L0 | 数据完整性（16 个文件行数、测试集 200 条、污染 36 条） |
| L1–L3 | 数值层双路径（BLEU/chrF 自实现 vs sacrebleu 逐句对照）+ 8 项体检 |
| L2.5 | 文档数字一致性（历史错值 / 样本量 / 推导值三层） |
| **L2.6** | **重算评测并与已入库 JSON 逐字段比对**（防手改） |
| L4 | 语义层多模型审查（不计入退出码，输出写作待办） |

---

## B.9 已知不可复现的历史项

| 项 | 原因 |
|---|---|
| 原型期 1.9 万 / 2.2 万 / 3.6 万句 | 中间产物未归档 |
| Qwen2.5-14B 训练（Loss 0.42） | 无脚本、无日志、无 checkpoint |
| 词义测验 40 题（v6 40% vs DS 25%） | 无归档，n=40 差异不显著，**不得作为结论引用** |
| 双裁判"一致率 66%" | 无口径可复现，且 448 题集已确认大面积泄漏 |
| v11 适配器 | 已弃用未保留，仅留训练日志与评测结果 |

**这些数字不得写进论文正文。** 正文中凡涉及处均已标注或删除。


---

## B.10 干净消融与 70K 结果

```bash
# 5K / 20K / 70K 的 164 题分数（release 包内即可复算）
mkdir -p /tmp/zhuang_70k
tar -xzf eval/results/ablation/scale_70000_pred.tar.gz -C /tmp/zhuang_70k
python eval/ablation_scripts/score_arm.py \
  --pred-dir /tmp/zhuang_70k/pred \
  --test eval/results/ablation/zb_test_full_200.json \
  --clean-ids eval/results/ablation/clean_ids_164.json \
  --out /tmp/zhuang_70k/scores.json

# 自建测试集（内部 226/100；公开版 222/98）
python eval/selfbuilt_scripts/score_selfbuilt_local.py \
  --data-dir eval/results/selfbuilt \
  --pred-file eval/results/selfbuilt/selfbuilt_results.tar.gz \
  --tag 70k
```

公开版也可以用一键包装（推荐）：

```bash
cd ZhuangLLM
python scripts/score_release.py --benchmark --arm 70k
python scripts/score_release.py --selfbuilt   # 公开集 222/98
```

70K−v10 的显著性使用 seed=42 的配对 bootstrap；本轮正文报告 2,000 次 corpus 重采样，自建集另报告 10,000 次句级重采样。
