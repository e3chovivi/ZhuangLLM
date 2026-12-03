# Chapter 4 Training, Experiments, and Negative Results

> All numbers are produced by `scripts/eval_zhuangbench.py`; see `论文_实验结果_正式表.md`.

---

## 4.1 Training Configuration

### 4.1.1 Base Model and Fine-Tuning Method

| Item | Value |
|---|---|
| Base model | Qwen3.5-9B |
| Fine-tuning method | QLoRA 4-bit (Unsloth) |
| LoRA rank / alpha | r=64 / α=128 |
| Learning rate | 6e-5 (main training: 2e-4 cosine in the first round) |
| Epochs | 2 |
| Context | 2048 (packed) / 8192 (long-document rounds, unpacked) |
| Random seed | v1=3407; v6–v10=33; clean ablation 2026=2026 |
| Hardware | Single GPU (4090 24G / 3090 48G / 4090 48G) |

**Why 9B rather than a larger model**: two reasons. ① **Engineering feasibility**: a 9B model can run QLoRA stably on a single 24–48G GPU (this project actually used 4090 24G and 3090/4090 48G), consistent with the low-cost constraint. ② **Attributability**: the comparison models here are large API models (with far more parameters than 9B), so under this setting the result that "the 9B student scores higher than the larger teachers" **cannot be due to parameter count** and can only come from the data. Conversely, with a 200B base model it would no longer be possible to separate the contributions of "data" and "parameters" from the results.

> *Caveat:* this paper does **not** run a "same data, different scale" or "same scale, different data" comparison, and therefore cannot claim that "the gains from data engineering can compensate for model scale". What can be said is that at the 9B scale this data enables the model to surpass larger zero-shot opponents on a specific task.

**Why QLoRA rather than full-parameter fine-tuning**: ① **Resource constraints**: full-parameter fine-tuning of a 9B model requires compute far beyond single-GPU memory and conflicts with the project's cost target. ② **Forgetting prevention**: QLoRA "grafts" Zhuang ability onto a frozen base and is in principle less likely to damage pre-existing abilities. It should be noted that this paper does **not** run a direct "QLoRA vs full-parameter" comparison, so the second point is a design rationale rather than an experimental finding; what was observed in 4.4.2 is that **continued-pretraining-style incremental training** causes bidirectional degradation (v8), which is not direct evidence about full-parameter fine-tuning.

### 4.1.2 Organisation of the Training Data

The 149,224 training items (+114 synonym/antonym augmentation = 149,338) are divided into five task categories, whose proportions are controlled by sampling during training:

> *Note:* the "seven categories" in Chapter 3 refer to the number of **construction scripts**; once written to disk they are merged by task into the **5 categories** in the table below. The two figures use different definitions and do not conflict.

> *Note:* the five categories in the table below sum to 149,224.

| Category | Items | Training sampling share | Note |
|---|---:|---:|---|
| Dictionary | 76,351 | Down-adjusted to ≤40% | Entries are naturally numerous; feeding all of them would degrade the model into a "dictionary lookup tool" |
| Constrained translation | 25,130 | Main component | Human parallel corpus |
| Distillation supplement | 30,882 | Base mix (v1): model-generated half 9.26%; both files 18.5% | Used only to supplement Zhuang-only monolingual text; half the answers are model-generated and half are human originals |
| Full-document/paragraph translation | 4,743 | Weighted | Long-document ability |
| Writing/continuation | 12,118 | Weighted | Generation ability |

**Lesson on proportion control** (from the first training round): the initial version let the dictionary account for 51% with no sampling control, and the model became heavily biased towards the "word lookup" task at the v1 stage, with translation ability correspondingly limited. Every subsequent round has enforced sampling proportions.

### 4.1.3 Training Strategy: Incremental Continued Training Rather Than Retraining

v1 through v11 are not eleven independent experiments but **a single incremental continued-training chain**: each round continues training from the previous round's adapter and is fed only the data newly added in that round.
Of these, **v11 has been discarded** (both directions degraded; see 4.4.7) and **v10 is the finally adopted version**.

This has two consequences:
- **Low cost**: 2,000–3,000 items per round, about 40 minutes
- **Limited attributability**: each round has a clear design intent, but most rounds change both the data composition and the number of training steps, so they are not strictly single-variable comparisons (4.4 annotates the confounders item by item)

The cost is that **errors accumulate along the chain**, and the effect of "continued training itself" cannot be excluded. This is stated explicitly in the attribution boundaries of Section 4.5.

---

## 4.2 Experimental Setup

### 4.2.1 Evaluation Benchmarks

**Main table: ZhuangBench** (publicly released by Zhang et al., 2024; 200 items).

It was chosen as the sole basis for external claims for three reasons:
1. **It is an external benchmark**, not one we built, ruling out the suspicion of self-validation
2. **Prior published results exist** for direct comparison (DiPMT++: best Chinese→Zhuang 16.4 BLEU @ Qwen-72B; best Zhuang→Chinese 31.9 BLEU @ GPT-4)
3. **It has three difficulty splits** (easy 75 / medium 60 / hard 65), revealing the ability distribution

**Secondary table: in-house test set** (226 Zhuang→Chinese items with human references and 100 Chinese→Zhuang items on the same topics; public versions 222/98, with 4/2 items withheld for privacy), used only as an internal iteration reference and not as a basis for claims.

### 4.2.2 Decontamination

A **substring-level** criterion is used: a test sentence (punctuation removed, lower-cased) counts as contaminated if it appears as a fragment in any training text.

**Result: 36 items removed, 164 retained.**

| Difficulty | Items | Contaminated | Contamination rate |
|---|---:|---:|---:|
| easy | 75 | **36** | **48%** |
| medium | 60 | 0 | 0% |
| hard | 65 | 0 | 0% |

**Contamination is heavily concentrated in the easy split**, because easy items come from primary-school textbooks and the dictionary-matched sentence pairs in the training data also include textbook sources—the two batches are homologous. medium/hard come from the Zhuang language proficiency examination and advanced textbooks, with no overlap with the training data.

**This distribution dictates that all subsequent reporting must be broken down by difficulty**—reporting only the overall score would mask the high contamination rate in the easy split.

### 4.2.3 Metrics and Statistics

| Item | Setting |
|---|---|
| BLEU | sacreBLEU, `effective_order=True`; Chinese output `tokenize=zh`, Zhuang output `tokenize=13a` |
| chrF | `sacrebleu.corpus_chrf` (corpus-level) |
| Significance | Paired bootstrap (sentence-level chrF), 10,000 resamples, seed=42 |
| Power | Minimum detectable effect (MDE) reported (80% power, α=.05 two-tailed) |

**Why MDE must be reported**: with 164 items, the standard deviation of sentence-level chrF is about 22 and the MDE is about 3.8 points. That is, **differences smaller than 3.8 points cannot be read off at this sample size in the first place**. Claiming "no statistical difference" without reporting the MDE would be rightly challenged by reviewers as "insufficient power".

### 4.2.4 Comparison Models and Conditions

| Model | Access | Thinking mode |
|---|---|---|
| DeepSeek-v4-flash | API | Off |
| GLM-5.3-flash | API | Off (batches for which this model cannot disable thinking are annotated) |
| Qwen3.8-flash | API | `enable_thinking: false` |
| MiMo-v2.6-flash | API | Explicitly disabled |
| GPT-6.2-sol | API | Off |

**Both prompt conditions are run**:
- **plain**: a plain prompt identical in conditions to those used for the local model (`请将下面的壮语翻译成中文。\n{原文}`), for fair comparison
- **strict**: output-format constraints appended for the API models, representing "the opponent's best state"

**Why both are reported**: MiMo differs by nearly 3× between conditions in Zhuang→Chinese (9.48 vs 28.05, ratio 2.96), showing that such models are extremely prompt-sensitive; both conditions should therefore be reported together.

---

## 4.3 Main Results

### 4.3.1 Chinese→Zhuang (This Work's Strong Direction)

| Model | Condition | n | BLEU | chrF |
|---|---|---:|---:|---:|
| **70K single-pass (this work, 9B)** | plain | 164 | **34.72** | **62.76** |
| **v10 (this work, 9B)** | plain | 164 | **28.95** | **60.17** |
| GPT-6.2-sol | plain | 164 | 10.02 | 40.80 |
| GLM-5.3-flash | plain | 163 | 9.52 | 40.65 |
| DeepSeek-v4-flash | strict | 164 | 11.27 | 40.40 |
| DeepSeek-v4-flash | plain | 164 | 10.82 | 35.66 |
| Qwen3.8-flash | strict | 164 | 0.55 | 21.81 |
| Qwen3.8-flash | plain | 164 | 0.38 | 20.16 |
| MiMo-v2.6-flash | plain | 164 | 0.06 | 9.81 |

> *GPT-6.2-sol protocol:* outputs were post-processed uniformly (strip Markdown markers and translator notes, keep the first body block); 6 of 164 items returned Chinese rather than Zhuang. The 70K single-pass run is the leak-free rerun configuration; see §4.3.3.

**By difficulty:**

| Model | medium | hard | easy |
|---|---:|---:|---:|
| **v10** | **65.49** | **55.15** | **66.69** |
| GLM-5.3-flash | 44.72 | 35.30 | 51.56 |
| DeepSeek (strict) | 42.14 | 36.29 | 53.05 |
| DeepSeek (plain) | 38.49 | 31.11 | 46.01 |

**Paired bootstrap (v10 minus each opponent, same plain condition):**

| Comparison | Difference | 95% CI | p | MDE | Verdict |
|---|---:|---|---:|---:|---|
| v10 − DeepSeek | +24.22 | [+20.90, +27.63] | <0.001 | 4.77 | **Significant** |
| v10 − GLM | +19.19 | [+17.07, +21.41] | <0.001 | 3.09 | **Significant** |
| v10 − Qwen | +40.99 | [+38.63, +43.39] | <0.001 | 3.39 | **Significant** |
| v10 − MiMo | +50.95 | [+48.52, +53.39] | <0.001 | 3.45 | **Significant** |

**Verdict**: in the Chinese→Zhuang direction, v10 leads the best-scoring plain-condition baseline (GLM) in each of the three difficulty splits, and a paired bootstrap was run for each split:

| Difficulty | n | v10 (corpus-level) | GLM (corpus-level) | Sentence-level mean difference | 95% CI (sentence-level) | Corpus-level difference | p | Verdict |
|---|---:|---:|---:|---:|---|---:|---:|---|
| medium | 60 | 65.49 | 44.72 | **+20.61** | [+17.45, +24.05] | +20.77 | <0.001 | Significant |
| hard | 64 | 55.15 | 35.30 | **+19.81** | [+16.03, +23.56] | +19.85 | <0.001 | Significant |
| easy | 39 | 66.69 | 51.56 | **+16.00** | [+12.14, +20.01] | +15.13 | <0.001 | Significant |

> *Note (definition):* the CIs and p-values come from **paired sentence-level chrF means**; the "corpus-level difference" is the direct subtraction of corpus chrF for the same two splits and can be checked against the main-table readings. The two differ slightly (e.g. medium +20.61 vs +20.77) because they are different estimators, not because of an arithmetic error.

The three split differences (+16.00 / +19.81 / +20.61) are about 3.4–6.7× the overall MDE (3.09–4.77 chrF); computed against each split's own MDE, the smallest multiple is about 2.8×. **This is the firmest conclusion of this work.**

> *Definition:* the three split-level differences use the best-scoring plain baseline in that split as the reference; per-split significance is measured by paired bootstrap (10,000 resamples, seed=42).

![Figure 3 Main results comparison](figs/fig3_main_results.png)

*Figure 3: Main results on the 164 clean items. Bars = corpus-level chrF under the plain prompt; hollow circles = strict prompt (run for only some baselines). (a) Chinese→Zhuang: the 9B model leads the best-scoring plain baseline (GLM) by +19.19 chrF (paired bootstrap, 10,000 resamples, 95% CI [17.07, 21.41], p<.001); the brackets show **paired difference intervals**, not per-model error bars. (b) Zhuang→Chinese: v10 / DeepSeek / GLM are within 2 points of one another, and no significant difference was detected in any pairwise comparison (p=0.886 vs DeepSeek, p=0.597 vs GLM); the vertical ruler marks the minimum detectable effect (≈3.8 chrF): differences smaller than this cannot be resolved at this sample size, so the text may only say "no difference was detected", never "equivalence".*

### 4.3.2 Zhuang→Chinese (A Direction That Must Be Interpreted by Difficulty)

| Model | Condition | n | BLEU | chrF |
|---|---|---:|---:|---:|
| DeepSeek-v4-flash | strict | 164 | 47.57 | **41.92** |
| DeepSeek-v4-flash | plain | 164 | 45.89 | 40.50 |
| **v10 (this work, 9B)** | plain | 164 | **46.06** | 40.03 |
| **70K single-pass (this work, 9B)** | plain | 164 | 45.90 | 39.67 |
| GLM-5.3-flash | plain | 161 | 42.65 | 40.45 |
| GPT-6.2-sol | plain | 164 | 41.66 | 37.96 |
| MiMo-v2.6-flash | strict | 164 | 32.26 | 28.05 |
| MiMo-v2.6-flash | plain | 164 | 4.09 | **9.48** |
| Qwen3.8-flash | strict | 164 | 18.58 | 16.92 |
| Qwen3.8-flash | plain | 164 | 2.45 | **6.31** |

> *Note:* because of account rate limiting, GLM failed to return valid output for some items, leaving 161–163 valid items (differing by direction), annotated in the table by actual count; this makes GLM's scores slightly less comparable, but its difference from v10 (0.42 chrF) is far below the MDE and does not affect the conclusion that no difference was detected.

**Overall the three systems (v10 / DeepSeek / GLM) are within 2 points of one another**, and the paired bootstrap shows:

| Comparison | Difference | 95% CI | p | MDE | Verdict |
|---|---:|---|---:|---:|---|
| v10 − DeepSeek (plain) | +0.19 | [−2.44, +2.81] | 0.886 | 3.76 | No significant difference detected |
| v10 − DeepSeek (**strict**) | −1.07 | [−3.69, +1.62] | 0.425 | 3.81 | No significant difference detected |
| v10 − GLM | +0.72 | [−1.87, +3.39] | 0.597 | 3.79 | No significant difference detected |

> *Note (definition):* the CIs in the table above come from **paired sentence-level chrF means**; the chrF in the main table is **corpus-level**.
> These are different estimators and may even have opposite signs (corpus-level v10 40.03 < DS plain 40.50, while the sentence-level mean difference is +0.19).
> The strict-condition row additionally reports DeepSeek under the strict prompt: 41.92 (higher than v10's 40.03), so that the comparison is not restricted to the plain condition.

**Corpus-level paired bootstrap (recomputing corpus chrF after each resample, on the same definition as the main table)**:

| Comparison | n | Difference | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| v10 − DeepSeek plain | 164 | **−0.47** | [−2.81, +2.01] | 0.696 | No significant difference detected |
| v10 − GLM plain | 161 | **+0.14** | [−2.52, +2.71] | 0.934 | No significant difference detected |

→ The corpus-level difference is **−0.47**, exactly corresponding to 40.03 − 40.50 in the main table. **Both definitions lead to the verdict of no difference detected, but with opposite signs**, and the paper must report both; otherwise readers cannot match the main-table readings to the significance tests.

**By difficulty, however, the trends differ (no split reaches significance):**

| Model | medium | hard | easy |
|---|---:|---:|---:|
| DeepSeek (plain) | 45.59 | **35.13** | 48.37 |
| GLM | 43.77 | 36.70 | 45.46 |
| **v10** | 42.67 | 34.88 | **54.04** |

**Against plain opponents, v10 leads by +6.16 points on easy (95% CI [−1.54, +13.69], p=0.105), trails by −3.53 points on medium ([−7.23, +0.23], p=0.069), and trails by −1.79 points on hard ([−5.39, +1.68], p=0.314); no split reaches significance. Against DeepSeek strict, however, medium is −5.25 (95% CI [−8.86, −1.68], p=0.005), a significant deficit.**

> *Note (definition):* the table above reports **corpus-level chrF** (easy +5.67 / medium −2.92 / hard −1.82);
> the differences cited in the text are differences in **mean sentence-level chrF**, and the two may have opposite signs. All significance verdicts follow
> the `bootstrap_by_difficulty` results actually resampled by `scripts/eval_zhuangbench.py`.

This difference must be reported faithfully; there are two possible explanations:

1. **The lead on the easy split partly reflects residual contamination**: 48% of the easy split was contaminated, and although 36 items have been removed, the remaining 39 may still share the training data's distribution (textbook-type items)
2. **v10's ability skews towards simple sentences**: the training data is dominated by sentence-pair translation (25,130 constrained-translation items), with only 4,743 full-document/paragraph items, so structural understanding of long, complex sentences is under-trained

**Explanation 2 is consistent with an early-project judgement**: the bottleneck in Zhuang→Chinese is "whole-sentence structural understanding" (word order, constituents, semantic reorganisation), not lexical mapping. After v9 added full-document training, the full-document holdout improved by 7.5 points, but overall Zhuang→Chinese improved by only 0.58.

**Statement of the conclusion**: in the Zhuang→Chinese direction, **no overall significant difference was detected** between this work and the best-scoring comparison model; by difficulty, v10 is ahead on simple sentences but significantly behind on the medium split against DeepSeek strict (−5.25 chrF, p=0.005). **This must not be written as an equivalence claim.**

---

## 4.3.3 Clean Data-Efficiency Rerun (2026-11-02)

To separate data scale, training recipe, and measurement validity, we reran 5K, 20K, and 70K nested subsets under the same Qwen3.5-9B base and QLoRA recipe (r=64, α=128, lr 6e-5, 2 epochs, sequence length 2048, seed 2026). Data were stratified from the 149,224-item pool with 5K ⊂ 20K ⊂ 70K. Inference disabled thinking, used greedy decoding with max_new_tokens=256, and loaded adapters directly. All scores use the 164-item decontaminated ZhuangBench subset.

| Arm | Chinese→Zhuang BLEU / chrF | Zhuang→Chinese BLEU / chrF |
|---:|---|---|
| 5K | 11.05 / 39.86 | 27.23 / 25.11 |
| 20K | 26.47 / 55.19 | 44.00 / 38.02 |
| 70K | **34.72 / 62.76** | **45.90 / 39.67** |
| v10 (incremental chain, reference) | 28.95 / 60.17 | 46.06 / 40.03 |

**Difficulty-level chrF:**

| Arm | zh→za easy | medium | hard | za→zh easy | medium | hard |
|---|---:|---:|---:|---:|---:|---:|
| 5K | 48.87 | 42.72 | 35.88 | 32.50 | 30.66 | 19.79 |
| 20K | 60.82 | 61.33 | 49.84 | 42.08 | 41.43 | 34.73 |
| 70K | 70.05 | 67.24 | 57.98 | 46.34 | 42.68 | 36.01 |
| v10 | 66.69 | 65.49 | 55.15 | 54.04 | 42.67 | 34.88 |

**Paired 70K−v10 tests (seed=42; 2,000 corpus-level resamples):**

| Direction / metric | Difference | 95% CI | p | Verdict |
|---|---:|---|---:|---|
| zh→za corpus chrF | +2.59 | [+0.58, +4.80] | 0.011 | 70K higher |
| zh→za corpus BLEU | +5.76 | [+2.13, +9.55] | 0.001 | 70K higher |
| za→zh corpus chrF | −0.37 | [−2.64, +2.00] | 0.766 | No difference detected |
| za→zh corpus BLEU | −0.16 | [−2.49, +2.44] | 0.952 | No difference detected |

**Conclusion.** Gains are largest from 5K to 20K. From 20K to 70K, Chinese→Zhuang still improves by +7.57 chrF, while Zhuang→Chinese improves by +1.65. The single-run 70K model significantly exceeds v10 in Chinese→Zhuang and shows no detected difference in Zhuang→Chinese. 70K is the best tested point on this translation benchmark, not an upper bound; 20K→70K still gains +7.57 chrF, so it cannot be called saturated; 100K/140K were not tested.

**Output health.** All three arms have thinking=0, empty=0, and no target-script failures. The 70K arm has no truncated outputs. The 5K Chinese→Zhuang arm has 12/200 (6%) and the 20K arm 3/200 (1.5%) truncated outputs; these were logged as warnings under a 50% hard threshold, so 5K scores carry this caveat.

**Why the old curve is invalid.** The 2026-10-30 run combined enabled thinking, extensive 512-token truncation, missing adapter keys during PeftModel merging, lost original scale samples, fresh re-sampling in the rerun, and changes in quantisation/direct adapter loading. Old values such as 20K Chinese→Zhuang chrF 16.77, 70K 19.33, and Zhuang→Chinese ≤4.5 do not represent translation ability, and the entire gap cannot be attributed to thinking alone.

**Boundaries.** The rerun uses fresh nested samples rather than byte-identical reconstruction of the lost files; no validation set was retained; the clean rerun has no no-dictionary arm; 70K and v10 have different data exposure; only translation benchmarks are compared.

---

## 4.4 Negative Results

This part is this work's most distinctive asset relative to comparable studies. Papers of this kind usually report only successes, and the details of failures are almost never published.

![Figure 4 Overview of negative results](figs/fig4_negative_results.png)

*Figure 4: Overview of negative results. (a) chrF change relative to each experiment's own baseline; all 9 comparisons in the figure are negative (the +6.74 "with retrieval reference" arm of v11 is positive and counts as a partial success; see the main text of 4.4.7); only retrieval arm D has a bootstrap interval (−1.97, 95% CI [−3.29, −0.90], significantly negative), and the other eight report no intervals in the source, hence the blank entries. (b) Two failures that cannot be measured in chrF: mechanical chunk pairing, where 20 of 69 spot-checked pairs were wrong (29%), and antonym substitution, where only 3 items held. **Row denominators differ** (226 Zhuang→Chinese and 100 Chinese→Zhuang items from the in-house set, not ZhuangBench); across rows only signs and magnitudes are comparable, not absolute sizes.*

### 4.4.1 Self-Generated Back-Translation Data from a Weak Model (v7, failed)

**Hypothesis**: once the model has basic translation ability, it can generate its own back-translation data.

**Procedure**: use v6 to back-translate monolingual Chinese articles, yielding 258 pairs, which are mixed with the v6 training set for continued training.

| Direction | v6 (baseline) | v7 | Change |
|---|---:|---:|---:|
| Zhuang→Chinese | 26.84 | 23.56 | **−3.28** |
| Chinese→Zhuang | 50.89 | 46.75 | **−4.14** |

**Conclusion**: self-generated data from a weak model is harmful. This is consistent with Edunov et al. (2018)—back-translation is effective only when the back-translation model is strong enough.

**Attribution boundary**: this round simultaneously involves three confounders—a reduced quota of human-annotated data, doubled training steps, and no early stopping. Strictly speaking it is therefore **correlational evidence**, not a single-variable causal conclusion.

### 4.4.2 Monolingual Continued Pre-training (v8, failed)

**Hypothesis**: adding 300万字 (3 million characters) of monolingual target-language corpus improves language understanding.

**Procedure**: continued pre-training on 300万字 (3 million characters) of monolingual extensive reading plus 2,638 pairs of official terminology, continuing from v6.

| Direction | v6 | v8 | Change |
|---|---:|---:|---:|
| Zhuang→Chinese | 26.84 | 25.71 | **−1.13** |
| Chinese→Zhuang | 50.89 | 47.51 | **−3.38** |

**Conclusion**: continued pre-training causes catastrophic forgetting, consistent with the observation of Thompson et al. (2019).

**Also confounded**: the same round mixed in an adjustment of the human-annotated data quota, so the attribution must be downgraded.

### 4.4.3 Lexical-Injection Prompting (Three-Arm Experiment, failed)

**Hypothesis**: injecting dictionary-matched vocabulary into the prompt before translation improves terminology consistency.

**Procedure**: a 2×2 four-arm comparison (v6 / DeepSeek × no assistance / term injection), run once for each cell.

| Model | No assistance | Term injection | Change |
|---|---:|---:|---:|
| v6 | 26.84 | 25.04 | **−1.80** |
| DeepSeek | 29.38 | 28.28 | **−1.10** |

**Conclusion**: **the same method harms both models**—with dictionary terms injected into the prompt, both the fine-tuned v6 and the un-fine-tuned DeepSeek drop, and the gap to DeepSeek after term injection widens from 2.54 to 3.24.

**Explanation**: our "longest-match + first dictionary sense" version is noisy (polysemous words take only the first sense, and entries that do not fit the context still match), acting as interference rather than a gain for the model. This is consistent with the conclusion of Zhang et al. (2024): what works is not a bare word list but **parallel example retrieval**.

**The value of this negative result**: it shows that "lexical mapping" is not the bottleneck in Zhuang→Chinese. The unarchived 40-item word-sense quiz is not used as evidence; the supported conclusion is only that terminology injection does not resolve whole-sentence translation, pointing tentatively to **whole-sentence structural understanding** as the bottleneck.

> *Data note:* an early 26-item pilot reported `DeepSeek 26.43 → 37.85 (+11.42)` and claimed on that basis "substantially beneficial for un-fine-tuned models". That pilot is voided (records in Supplementary Material S2):
> ① 81% of the outputs were empty in each GLM arm; ② 84% of DeepSeek's +11.42 was concentrated in 4 classical-novel items, where the model recited the source text verbatim (chrF 94–95) rather than translating; ③ re-running the same 4 items makes the recitation disappear (94 → 22–30), i.e. it is not reproducible.
> The table now uses measured values on the 226-item clean test set (Supplementary Materials S2, S4).

### 4.4.4 Vector-Retrieval Reference Injection (failed)

**Hypothesis**: with a Zhuang–Chinese cross-lingual embedding model and a reranker trained, retrieving similar sentences and injecting them into the prompt as references improves translation.

**Procedure**: a four-arm experiment, incrementally building from no assistance up to the full "retrieval + reranking" chain.

| Arm | Configuration | Result |
|---|---|---|
| A | No assistance | Baseline |
| B | + Vector retrieval | No effect |
| C | + Retrieval + reranking | Gain within noise |
| D | Strictest condition | **−1.97 (CI [−3.29, −0.90], significantly negative)** |

**Root cause**: the retrieval library and the test items come from mismatched domains. 87% of the library consists of government reports while the test items are prose fiction, so the library contains no near-neighbour translations of these sentences at all, and retrieval can only return "the most similar but topically unrelated" sentences.

**This result does not conflict with the conclusion of Zhang et al. (2024)**: their setting is "when the model has almost zero ability in the language, providing references yields substantial improvement"; what this paper tests is "whether references still yield gains after fine-tuning"—no positive gain was observed under this paper's experimental conditions. The two address different ability regimes.

**The methodological value of this negative result**: a single data-construction bug can flip the direction of an experimental conclusion entirely (we at one point concluded "retrieval is harmful", and after fixing the data it became "retrieval is harmless"). **Any retrieval-augmentation experiment must first check the quality of the references.**

#### 4.4.4.1 The Reranker: v1/v2a Failed; v2 Trained Successfully but Brings No End-to-End Benefit (updated 2026-10-24)

The C arm in the table above only says "gain within noise". The reranker line actually ran three failed rounds plus one successful-but-misdirected round (v2), and **the conclusion is more nuanced than "all failed"**: v1/v2a failed due to implementation defects, while v2 trained successfully but was aimed at the wrong task. Round-by-round record:

| Round | Approach | Claim at the time | Actual situation after recomputation |
|---|---|---|---|
| 1 | bge-reranker-base with a binary classification head + hard negatives mined by BM25 | Positive example ranked 1st = 99.35% | **89.6% of training samples had no negative examples** (BM25 could not mine cross-lingually: the median coverage of Zhuang words in the Chinese vocabulary was 0.00%) → the model was fed pure positives and learned to "judge everything positive"; of 611 items in the evaluation set, 547 had only 1 candidate, handing out 89.5% for free; AUC on the real test set was 0.893 (not 0.984, which was training-set self-evaluation) |
| 2 | Negatives mined with the embedding model + same-language negatives + length alignment | Samples with no negatives 0% | Frozen encoder, only the head trained: the query was ignored entirely (standard deviation 0.033), positive examples won 30% |
| 3 | Full-parameter fine-tuning | Began reading the query | Standard deviation 0.998 (the query was indeed read), but **positive examples won only 23%** (chance is 50%)—the model learned to discriminate, but in the wrong direction |
| **4 (v2, 2026-10-24)** | **New base (Qwen3-Embedding, already aligned on Zhuang–Chinese) + single logit + in-group listwise softmax + train/dev/test split by article** | **R@1 0.507 → 0.663 (+15.7 pts)**; R@5/R@10/MRR all rise; length shortcut excluded (sorting by length alone is worse than chance: R@1 0.047/0.084 vs 0.167); dev AUC 0.498→0.841, positive–negative margin +16.7→+34.4, still rising every epoch | **Trained successfully**, but it solves **Task A (translation memory: is this sentence's own translation in the library?)** rather than **Task B (is this reference useful for translation?)** — cross-task R@1 only 0.376 (chance 0.167), median score margin negative (−4.62) |

**Three root causes**: ① the loss used a randomly initialised binary head with pairwise cross-entropy, deviating from the mainstream single-logit + in-group listwise softmax;
② all cross-lingual pairs were "Zhuang q + Chinese d", so the model learned the shortcut "different languages = relevant"; ③ the example library held only 157–611 items, so the ceiling on reranking was set by the library's size.

**Figures that must not be cited**: `99.35% accuracy`, `AUC 0.984`, and `47,555 training pairs`—all three are false reports from the first round and have been voided.

**End-to-end check added after round 4 (v2)** — the first genuine end-to-end test in this project (candidate pool produced by the actual vector model; the library covers the test items):

| Arm | Condition | chrF | vs. A |
|---|---|---:|---:|
| A | No reference (bare) | **27.41** | — |
| B | Vector + rerank top-1 reference | **21.91** | **−5.50** [−8.73, −2.40] |
| C | Random reference (placebo) | 25.35 | −2.05 [−4.05, −0.34] |

Paired bootstrap, 5,000 resamples, n=120; all three 95% CIs **exclude 0**. **B is 3.45 points worse than C** (CI [−6.71, −0.25]): the loss is not merely a longer prompt — the retrieved content itself has an additional negative effect.

**Updated conclusion**: the reranker is effective as a **retrieval component** (translation memory, similar-sentence search, deduplication) but ineffective as a **translation-augmentation component** — it optimises "is this the translation of this sentence", whereas translation needs "is this reference useful"; these are not the same task.

**A positive conclusion that can be stated**: **a reranker must be in the same language as the corpus**. bge-reranker-base works on Chinese–English data, but when transferred zero-shot to Zhuang all candidates score 0.000–0.003, with no discriminative power.

### 4.4.5 Antonym Substitution (failed)

See 3.5.2 in Chapter 3: under the broad criterion all outputs were ill-formed sentences, and after tightening only 3 items held. The conclusion is that antonym substitution is systematically inapplicable to real corpora, not a matter of tuning.

### 4.4.6 Mechanical Paragraph Pairing (QC failed)

See 3.4.2 in Chapter 3: chunks were paired by index, and spot-checking 69 pairs from articles with "matching chunk counts" **found 20 errors (29%)**. This shows that matching chunk counts is not a valid proxy for pairing quality.

### 4.4.7 Training-Format Drift (v11, failed)

**Hypothesis**: v10 has seen 40,174 "reference vocabulary" items (word-level) but never "reference example sentences" (sentence-level), and therefore copies a whole-sentence reference as if it were content to be translated. v11 explicitly teaches it to distinguish the two during training.

**Procedure**: continued training from v10 for 6,071 items = 2,054 anchor items (2,096 minus 42 held out to the 123-item validation set; anti-forgetting) + 1,750 rule-injection items + 1,743 reference-injection items + 524 anti-copying reinforcement items.

| Test item | v10 | v11 | Change |
|---|---:|---:|---:|
| Zhuang→Chinese, 226-item set (no reference) | 27.74 | **22.55** | **−5.19** |
| Zhuang→Chinese + retrieval reference, 120 | 25.88 | **32.62** | **+6.74** |
| Chinese→Zhuang, 100-item set | 55.33 | **46.74** | **−8.59** |

> **Note**: +6.74 is relative to v10+reference (25.88), not to v10 bare (34.02); v11+reference 32.62 is still 1.40 below v10 bare. The 27.74/55.33 figures use the v11 evaluation setting (max_new differs from the 2026-11-02 in-house run); both are real.

**The half that succeeded**: the copying rate fell from 12% to 1%, and overlap with the reference fell from 17.9 to 2.9 characters (close to the 2.3 of using no reference at all), showing that "use the reference without copying" was indeed learned.

**The half that failed**: pure translation ability degraded significantly. The root cause is that **pure translation samples were diluted to 34%**—66% of samples carried a rule/reference/anti-copying prefix, and the model became biased towards the "prefixed" input distribution, handling bare inputs worse. **This is homologous to the failure of v8** (one is drift introduced by external data, the other drift introduced by training format), and the mechanism in both cases is catastrophic forgetting.

**Verdict**: v11 is discarded and v10 remains the default. This is the seventh negative result of this work: **training-distribution drift (even when the added data is itself correct) also causes ability degradation**.
Cost: 13.87 CNY, 86 minutes.

---

## 4.5 Ablation Experiments

### 4.5.1 Language Identification: Rules vs Agent

(Completed; see `论文_消融实验_分类判定.md`)

**Core numbers**: on a 600-document sample, the overall CJK-ratio method achieves an overall agreement of **84.0%** but a recall of **0/89** on the "Zhuang–Chinese bilingual" class; the body-line language-composition criterion achieves a recall of **96.6% (86/89)**.

**Significance**: overall metrics mask failure on critical classes. With the naive rule, all 656 parallel documents would be misclassified as monolingual.

### 4.5.2 Training-Data Order (Not Done, and Will Not Be Done)

*Note:* this section originally planned to test whether the "vocabulary → short → medium → long" curriculum order outperforms random order.

**Cancelled after verification**: v10's actual training data (2,096 items) has a level sequence that **follows a random distribution** (739/2,095 inversions) and **was never organised in curriculum order**.

The ablation would therefore test a strategy that **the current pipeline never used**. Whatever the result, it could not support a positive claim, so it is not run.

**The relevant statements should be downgraded to historical background in the paper** (see §5.5.5, Limitations).

### 4.5.3 Ablations Not Yet Run (Stated Faithfully)

| Ablation | Status | What is missing |
|---|---|---|
| Alignment quality: mechanical pairing vs semantic alignment | Not done | Requires rebuilding the old data + 2 training runs |
| Agent strength: strong vs weak model for judgement | Not done | Requires 1 training run + judgement cost |
| Distillation share: 0% vs 20.7% of files (10.3% model-generated answers) | Not done | Requires 2 training runs |

**This is an explicit gap in this chapter.** Reviewers are entitled to require these, and this paper lists them faithfully.

---

## 4.6 Comparison with Prior Work

### 4.6.1 Comparison with the Original ZhuangBench Paper

Both in the Chinese→Zhuang direction, on the same test set:

| Method | Model | Chinese→Zhuang BLEU | Zhuang→Chinese BLEU |
|---|---|---:|---:|
| Qwen-72B-chat + DiPMT++ (best Chinese→Zhuang in the original paper) | Qwen-72B | **16.4** | 27.3 |
| GPT-4 + DiPMT++ (best Zhuang→Chinese in the original paper) | GPT-4 | 15.7 | **31.9** |
| **v10 (this work)** | **9B open-source** | **28.95** | 46.06 |
| Difference (against each best) | — | **+12.55** | **+14.16** |

> *Definition:* in the original paper's Table 1, the **highest value in the All column for Chinese→Zhuang is Qwen-72B-chat + DiPMT++ at 16.4/45.1** (GPT-4 is 15.7/46.1, with higher chrF but lower BLEU).
> Under the BLEU definition, the Chinese→Zhuang difference is therefore computed against 16.4 (**+12.55**). Under the chrF definition, GPT-4 + DiPMT++ is 46.1 / 29.1 and ours is 60.17 / 40.03; **the two definitions must not be mixed**.

**Comparability boundaries (which must be stated alongside)**:

1. They use **training-free ICL**, whereas we use **parameter fine-tuning**. This is not "we are stronger under the same method" but "**on the same benchmark, the fine-tuning route reaches a higher ceiling than the prompting route**".
2. They do not report decontamination; we removed 36 Zhuang-side items (18%; 65 items / 32.5% under the bilateral criterion). **This comparison is conservative for us**—had all 200 items been retained, our score would be higher.
3. Their reported 16.4 is over all 200 items; our 28.95 is over the 164 clean items.

**The judgement offered by the original paper itself** (Table 1): fine-tuned Llama-2-7B reaches 6.5 BLEU on Chinese→Zhuang, and the authors conclude that "training-free methods approach or even exceed fine-tuning of small models".

**Our results provide a counter-example-like numerical reference, but do not overturn this judgement**: with a sufficiently fine-tuned 9B model, Chinese→Zhuang reaches 28.95, **1.77×** the best training-free result (16.4; 164 items here vs 200 in the original paper—not the same denominator; see 4.6.3). The original judgement concerned Llama-2-7B fine-tuning; this work uses a 9B base, 149,224 items, and a different training budget, so it shows only that the fine-tuning route can reach a higher score in this 9B configuration—not that 7B fine-tuning would also exceed training-free prompting.

### 4.6.3 Numerical comparison with all public ZhuangBench results

The table lists verifiable numbers. Beyond this work and the original paper, we found no other public work reporting absolute scores on the full 200-item ZhuangBench (search scope in item 1 below).

| Setting | Chinese→Zhuang BLEU (best) | Zhuang→Chinese BLEU (best) |
|---|---:|---:|
| Original paper, Table 1 (training-free ICL, 200 items) | 16.4 (Qwen-72B + DiPMT++) | 31.9 (GPT-4 + DiPMT++) |
| This work (same benchmark, full 200 items) | **32.20** | **47.06** |
| This work (decontaminated 164 items, main table) | **28.95** | **46.06** |

Even under the stricter 164-item basis (fewer items), both numeric values exceed the highest 200-item figures reported in the original paper.

**Comparison boundaries (all required)**:

1. **Search scope**: ACL Anthology and arXiv cs.CL, as of 2026-10. The search covers English-language literature and major venues; results in other channels may exist.
2. **Comparability of later work**: ZhuangRules (ACL 2025) and similar follow-ups report gains on their **own rule-application subsets** (e.g. +13.1% BLEU) without absolute scores directly comparable to the full 200-item ZhuangBench; they are therefore **not included** in the table.
3. **Different routes**: the original paper is training-free ICL; this work is parameter fine-tuning. This compares the scores reachable by two routes on one benchmark, not the superiority of one method.
4. **Different sample bases**: 200 items vs the 164-item main table. **Fewer items with higher scores**, so the comparison is conservative for us.
5. **Time-dependence**: the "not found" statement is time-bound, limited to publicly available literature up to 2026-10.

> **Wording discipline**: this paper performs numerical comparison only; it does not use evaluative terms such as "strongest", "state-of-the-art", or "dominates". Such terms imply that all possible approaches have been exhausted, which this work does not claim, and any "best" is bounded by search scope and time.

### 4.6.2 Comparison with Large API Models

See 4.3 for details. Core conclusion: **on this benchmark under the plain prompt condition, the 9B model's Chinese→Zhuang chrF is 16.00–20.61 points higher than the best-scoring API comparison (p<0.001 for all three splits); in the Zhuang→Chinese direction no significant difference was detected against DeepSeek or GLM (MDE 3.76–3.81 chrF).**

---

## 4.7 Chapter Summary

| Conclusion | Strength of evidence |
|---|---|
| In Chinese→Zhuang, the 9B model leads the best-scoring plain comparison in that split by 16.00–20.61 points | **Strong** (ahead on all three difficulty splits; the smallest difference is about 3.3× the overall MDE and about 2.8× the split-specific MDE; p<0.001) |
| In Zhuang→Chinese, no significant difference was detected against the best-scoring API model | **Moderate** (the sample suffices only to detect differences above 3.8 points) |
| In Zhuang→Chinese the trends across difficulty are opposed (ahead on easy, slightly behind on hard) | **Moderate** (single benchmark; contamination concentrated in easy items) |
| Self-generated data from a weak model is harmful | **Moderate** (confounders present; correlational evidence) |
| Monolingual continued pre-training is harmful | **Moderate** (as above) |
| Lexical injection harms both fine-tuned and un-fine-tuned models | **Moderate** (measured on 226 items, both models drop; the earlier "+11.42 beneficial for un-fine-tuned" came from a voided pilot) |
| Retrieval augmentation yields gains within noise in broad-domain settings | **Moderate** (four arms + noise floor; but the retrieval library has zero coverage of the test items, so the conclusion cannot be extrapolated to "retrieval is useless") |
| The self-trained reranker (v2) works for retrieval but not for translation augmentation | **Strong** (v2 R@1 0.663; end-to-end chrF −5.50, 3.45 worse than a random reference; all CIs exclude 0) |
| Rule-based criteria fail on the critical class | **Strong** (600-document ablation, recall 0%) |
| The effect of training-data order | **Not claimed** (v10 did not use this strategy; see 4.5.2) |

**An honest overall assessment**: the Chinese→Zhuang conclusion is firm; for Zhuang→Chinese we can only say "no difference was detected", and by difficulty there are clear weaknesses; apart from the 5K/20K/70K data-scale ablation, only one component ablation was performed, which is the largest gap to fill before submission.
