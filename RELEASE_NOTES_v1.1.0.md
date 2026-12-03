# Release v1.1.0 — 2026-11-09

**Status**: Preprint / Technical Report, not peer-reviewed.

## Highlights

- 4,455 篇原始文档 → 149,224 条主池数据（+114 增强 = 149,338 条可训练样本）；14 处人类介入；7 项失败实验。
- v10：ZhuangBench 164 题，中→壮 **28.95 BLEU / 60.17 chrF**，壮→中 **46.06 / 40.03**。
- 70K 单次训练：中→壮 **34.72 / 62.76**，壮→中 **45.90 / 39.67**；中→壮显著优于 v10（chrF +2.59，p=0.011），壮→中未检出差异（p=0.766）。
- 公开 5K/20K/70K 预测、分数、自建测试集与可移植评分脚本。
- 总成本约 **800 元**：DeepSeek API 约 300 元 + 租 GPU 约 500 元，单卡 24G QLoRA。

## 2026-12-03 update

- Fixed 31 duplicated Chinese reference paragraphs in the public test sets (21 za→zh, 10 zh→za); the Zhuang side was unchanged.
- Recomputed self-built scores on the public sets: v10 33.15 / 28.69 (za→zh) and 21.74 / 55.03 (zh→za); 70K 33.70 / 29.07 and 24.27 / 57.58. Internal 226/100 values remain in the tarball's `scores.txt`.
- The 164-item main table is unaffected.

## What's included

- `paper/full/`: 中英文全稿；`paper/zh/`, `paper/en/`: 五章快照。
- `data/test_sets/`: 公开版 98 / 222 条（研究用途；6 条隐私稿件已撤下）。
- `eval/results/ablation/`: 5K/20K/70K 预测、manifest、分数表。
- `eval/results/selfbuilt/`: v10/70K 自建集预测（tarball 内 `scores.txt` 同时列 internal 226/100 与 public 222/98）。
- `scripts/score_release.py`: 一键复算。
- `rules/grammar_rules.jsonl`: 292 条壮汉语法规则。
- `NOTICE.md`, `SOURCES.md`, `DATA_LICENSE.md`: 许可、来源与撤下机制。

## Reproduce

```bash
python scripts/score_release.py --benchmark --arm 70k
python scripts/score_release.py --selfbuilt
```

## Known limitations

- No native-speaker human evaluation yet.
- Un-finetuned base check is an informal observation only (BLEU near 0, not a full run, predictions not shipped); no random-sampling control; 100K/140K untested.
- Substring-level decontamination only; in-house test sets are same-domain, not true out-of-domain.
- 5K Chinese→Zhuang has 6% truncation; 70K has none.

## Citation

See `CITATION.cff`. This is a preprint / technical report; please cite the version and note that it is not peer-reviewed.
