# Appendix B: Reproduction Commands

> Every number in the main paper can be reproduced with the commands below. Run them from the project root; dependencies are `python3` and `sacrebleu` (≥2.6).
> If any command's output disagrees with the text, the data or scripts have been modified — establish why before citing the number.

---

## B.1 Environment

```bash
python3 -m pip install sacrebleu openpyxl   # evaluation and dictionary reading
# If system Python is PEP 668-managed, use a venv:
python3 -m venv .venv && .venv/bin/pip install sacrebleu openpyxl
```

**Data locations**: `最终训练数据/` (149,224 instances across 4 task directories), `审计报告_十八/zb_test_full_200.json` (ZhuangBench, 200 items), `审计报告_十八/zb_v10/`, `zb_plain/`, `zb_final/` (model predictions).

---

## B.2 Corpus and data scale

| Number in text | Meaning | Command |
|---|---|---|
| 4,455 documents / 2,502万字 | Cleaned corpus size | `find *清洗结果 -name "*.md" \| wc -l` → 4455; sum `len(text)` over all files → 25,020,143 characters |
| 3,411 / 656 / 388 | Documents per category | `ls *清洗结果/纯壮语/*.md \| wc -l`, etc. |
| 149,224 | Training instances | `cat 最终训练数据/*/*.jsonl \| wc -l` |
| 114 | Synonym/antonym augmentation | `cat 增强数据_同义反义/*.jsonl \| wc -l` (111 synonym + 3 antonym) |
| 149,338 | Total including augmentation | 149,224 + 114 |
| 79.3% | Share of human-authored targets | `(149224 − 30882) / 149224` = 118,342 / 149,224 = 79.3% |
| 20.7% | Share of model-involved data (file level) | 30,882 / 149,224; of which **model-generated answers** are 15,441 (10.3%), the other half being human Zhuang source text |
| 9.26% | Distillation share during training sampling | 7,000 / 75,606 (see `训练混合集/train_mix_v1.jsonl`) |
| 205 / 26,945 | Scripts / lines | `find . -name "*.py" -not -path "./figs/*" -not -path "./复核备份*" -not -path "./release*" \| wc -l`; same with `-exec cat {} + \| wc -l` |
| 23,968 / 52,383 | Zhuang–Chinese / Chinese–Zhuang dictionary entries | `python3 -c "import openpyxl; print(openpyxl.load_workbook('壮汉词典.xlsx',read_only=True).active.max_row)"` (subtract 1 for header) |

---

## B.3 Decontamination (Section 3.6 / Figure 2)

```bash
cd <repo_root>
python3 scripts/eval_zhuangbench.py | head -12
```

Expected output:

```
  Zhuang-side decontamination removes 36 items → 164 for the main table
  Chinese-side decontamination removes 57 items
  Either side (strict basis): 65 items → 135 doubly-clean items
  easy:   za 36/75   zh 56/75   either 64/75
  medium: za  0/60   zh  1/60   either  1/60
  hard:   za  0/65   zh  0/65   either  0/65
```

Criterion: a test item (Zhuang side or Chinese side) is contaminated if, after punctuation removal and lower-casing, it occurs as a substring of any training text in `最终训练数据/`.

**Optional** — implementation-independent check:

```python
import json, re, glob
def clean(s): return re.sub(r"[^\u4e00-\u9fffA-Za-z]", "", s or "").lower()
blob = "\n".join(clean(m.get("content",""))
                 for p in glob.glob("最终训练数据/**/*.jsonl", recursive=True)
                 for line in open(p, encoding="utf-8")
                 for m in json.loads(line).get("conversations", []))
T = json.load(open("审计报告_十八/zb_test_full_200.json", encoding="utf-8"))
print("za:", sum(1 for r in T if clean(r["za"]) in blob))   # 36
print("zh:", sum(1 for r in T if clean(r["zh"]) in blob))   # 57
```

---

## B.4 Main results (Section 4.3 / Figure 3)

```bash
python3 scripts/eval_zhuangbench.py
```

Expected (164-item clean subset, plain prompt, corpus-level chrF / BLEU):

| Direction | Model | chrF | BLEU |
|---|---|---:|---:|
| Zhuang→Chinese | v10 | 40.03 | 46.06 |
| Zhuang→Chinese | DeepSeek-v4-flash | 40.50 | 45.89 |
| Zhuang→Chinese | GLM-5.3-flash | 40.45 | 42.65 |
| Chinese→Zhuang | v10 | 60.17 | 28.95 |
| Chinese→Zhuang | DeepSeek-v4-flash | 35.66 | 10.82 |
| Chinese→Zhuang | GLM-5.3-flash | 40.65 | 9.52 |

**Tokenisation**: `tokenize=zh` for Chinese output, `tokenize=13a` for Zhuang output. **Using the wrong one is destructive** — for Zhuang, `13a` gives 28.95, `zh` gives 27.85, `none` gives 23.11.

---

## B.5 Statistical tests (Section 4.3 / Figure 3)

```bash
python3 scripts/eval_zhuangbench.py | sed -n '/配对 bootstrap/,/敏感性分析/p'
```

Three sets of expected values, corresponding to the three bases used in the paper:

| Basis | v10 − DeepSeek (Zhuang→Chinese) | v10 − GLM (Chinese→Zhuang) |
|---|---|---|
| **Sentence-level chrF mean** (paired bootstrap, 10,000 resamples, seed=42) | +0.19 [−2.44, +2.81], p=0.886 | — |
| **Corpus-level chrF** (corpus recomputed on each resample, 2,000 resamples) | −0.47 [−2.81, +2.01], p=0.696 | +19.68 [+16.64, +22.49], p<0.001 |
| By difficulty (sentence mean, each split vs its strongest plain baseline) | easy +6.16 [−1.54,+13.69] p=0.105; medium −3.53 [−7.23,+0.23] p=0.069; hard −1.79 [−5.39,+1.68] p=0.314 | medium +20.61 [+17.45,+24.05]; hard +19.81 [+16.03,+23.56]; easy +16.00 [+12.14,+20.01], all p<0.001 |

**Why two bases**: the main table reports corpus-level scores (aggregated over all n-grams), whereas a mean of sentence-level scores is a different estimator whose **sign can differ** (here 40.03 < 40.50 while the sentence-mean difference is +0.19). The paper reports both so that the main table and the significance test can be reconciled.

**MDE**: 3.76–4.77 chrF (varies with the comparison; 80% power, two-sided α=.05).

---

## B.6 Sensitivity analysis (Section 3.6.1 / §5.5.3)

```bash
python3 scripts/eval_zhuangbench.py | sed -n '/敏感性分析/,/结果:/p'
```

Expected (135 doubly-clean items):

| Direction | Comparison | Difference | 95% CI | p |
|---|---|---:|---|---:|
| Zhuang→Chinese | v10 − DeepSeek plain | −0.93 | [−3.49, +1.70] | 0.508 |
| Zhuang→Chinese | v10 − DeepSeek strict | −2.64 | [−5.25, +0.02] | 0.052 |
| Chinese→Zhuang | v10 − DeepSeek plain | +24.70 | [+20.94, +28.54] | <0.001 |
| Chinese→Zhuang | v10 − DeepSeek strict | +20.02 | [+17.22, +23.07] | <0.001 |

Conclusion: changing the criterion does not change the direction or the significance of any result.

---

## B.7 Classification ablation (Section 4.5.1 / Section 5.2)

```bash
python3 scripts/ablation_classification.py
```

Expected: naive rule (overall CJK ratio) overall agreement **84.0%**, parallel-article recall **0.0% (0/89)**; structural criterion overall **75.7%**, recall **96.6% (86/89)**, F1 **54.1**, precision **37.6%**.

`random.seed(2026)` with path-sorted sampling for reproducibility.

---

## B.8 One-command validation

```bash
bash check.sh    # exit 0 = pass; 1 = warnings; 2 = severe inconsistency
```

Five gates:

| Gate | What it checks |
|---|---|
| L0 | Data integrity (row counts of 16 files, 200 test items, 36 contaminated) |
| L1–L3 | Numeric dual-path (self-implemented BLEU/chrF vs sacrebleu, sentence by sentence) + 8 integrity checks |
| L2.5 | Document–number consistency (legacy values / sample sizes / derived values) |
| **L2.6** | **Recompute evaluation and compare field-by-field against the stored JSON** (catches hand edits) |
| L4 | Semantic multi-model review (advisory only, not part of the exit code) |

---

## B.9 Known non-reproducible historical items

| Item | Reason |
|---|---|
| Prototype-era figures (19k / 22k / 36k sentences) | Intermediate artefacts not archived |
| Qwen2.5-14B training (loss 0.42) | No script, no log, no checkpoint |
| Word-meaning quiz, 40 items (v6 40% vs DeepSeek 25%) | Not archived; n=40, difference not significant — **must not be cited as a conclusion** |
| Dual-judge "66% agreement" | No reproducible basis; the 448-item set has since been found to be extensively contaminated |
| v11 adapter | Discarded and not retained; only training log and evaluation results remain |

**None of these may appear in the paper body.** All such references have been flagged or removed.
