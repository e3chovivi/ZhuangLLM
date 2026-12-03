# Chapter 3 Human-Guided Agentic Data Engineering for Zhuang–Chinese Translation


---

## 3.1 Problem Setting: Why Zhuang–Chinese Translation Must Take the Data-Engineering Route

Zhuang (Vahcuengh) is the language of the Zhuang people. Its speaker population is sizeable, yet in terms of natural language processing resources it is a typical extremely low-resource (XLR) language: publicly available Zhuang–Chinese parallel corpora amount to only tens of thousands of sentences, scattered across non-standard corpus forms such as government gazettes and textbooks. ZhuangBench, released by Peking University, is currently the only public Zhuang–Chinese evaluation benchmark, and its construction was motivated precisely by the fact that "existing large models have almost zero ability in Zhuang" [^1].

This constraint imposes two premises that differ from mainstream low-resource research:

**First, no large-scale annotation workforce is available.** Zhuang-language research has centred on linguistic description and lacks a history of large-scale collaborative annotation. Any scheme that relies on "recruiting native speakers to proofread item by item" is infeasible within the project cycle.

**Second, the available teacher models are weak.** General-purpose large language models perform poorly in zero-shot Zhuang–Chinese translation—on ZhuangBench, GPT-4 under direct prompting attains a BLEU close to 0 [^1]. This means that the mainstream route of "using a strong model to synthesise high-quality translation data at scale" lacks a reliable starting point.

This work is therefore positioned not as a new data-augmentation trick but as an answer to a division-of-labor question: **for a language that has neither annotation manpower nor a strong teacher, how should humans and agents divide the work so that a usable translation model can be built at an affordable cost?**

### Relation to the Earlier Prototype Work

The project has gone through two stages. The earlier prototype began in March 2023 and validated methodological feasibility on a public parallel corpus of roughly 2万 (20,000) sentences at the time, establishing the basic recipe of "punctuation-based sentence alignment — dictionary-constrained injection — monolingual synthesis — sequenced training". The current stage (2026) is an engineering rebuild that redoes the entire pipeline on multi-source public corpora.

**The two stages are about three years apart, and the technical conditions have changed substantially**: the final earlier prototype used Qwen2.5-7B-Instruct with 4-bit LoRA; an earlier 14B attempt has no script or checkpoint and is listed only as a non-reproducible historical item, whereas the current stage uses QLoRA on Qwen3.5-9B; the data scale and corpus sources of the earlier stage are not comparable to those of the current one. The earlier work can therefore serve only as **a source of methodological hypotheses**, and its numerical results should not be placed side by side with those of the current stage.

**This chapter discusses only the current pipeline.** The engineering record of the earlier work is incomplete—some steps were carried out with small ad-hoc tools and manual operations, no reproducible data pipeline was formed, and the original intermediate artefacts were not archived. Every number that appears in this chapter comes from the current stage's artefacts and can be recomputed item by item.

---

## 3.2 Overall Pipeline

The pipeline consists of five stages, operating under a three-layer division of labor: the **judgment layer** (language identification, alignment, quality control) is executed automatically by AI agents, emitting only labels/indices/booleans and cross-checked against independent criteria—which are themselves the engineered forms of linguistic knowledge (orthography, structural language features, dictionaries); the **generation layer** anchors its training targets to human text (controlled-distillation share and sampling down-weighting in 3.5.4); the **decision layer** is performed entirely by humans—a total of **14** human interventions across the project, 2 of which corrected blind spots of the AI pipeline; details in the table below.

```
Stage A  Corpus acquisition         multi-source public corpora → 4,455 Markdown files (2,502万字, 25.02 million characters, incl. whitespace)
Stage B  Language identification    AI-agent classification → Zhuang-only 3,411 / Zhuang–Chinese bilingual 656 / Chinese-only 388
Stage C  Alignment and QC          punctuation-based sentence splitting + semantic alignment + QC agent → parallel sentence pairs
Stage D  Data construction          synonym substitution + five task classes entering final data (two scripts deleted; written to disk as 4 task directories) → 149,224 items (+114 augmentation = 149,338)
Stage E  Training and evaluation    Qwen3.5-9B QLoRA (v1→v11) → ZhuangBench
```

**Figure 1** gives an overview of the full chain. The colour coding in this figure is central to this chapter: **blue = written or decided by humans, orange = AI judgement (emitting only labels/indices/booleans), red = AI generation**. Red appears only in the model-generated half of the controlled distillation: 10.3% of full-pool targets and 9.26% of the base mix (v1) sample. The two distillation files together account for 20.7% at file level, but half of their answers are human Zhuang originals and must not be coloured as AI generation.

![Figure 1 The full data-engineering chain](figs/fig1_pipeline.png)

*Figure 1: The full data-engineering chain. 4,455 raw documents (2,502万字 / 25.02 million characters) → 149,224 training items. Colour = data source: blue = human-written/decided, orange = AI judgement, red = AI generation (controlled distillation supplement only). Each of the three AI-judgement steps emits about 40 tokens per document; having the model "rewrite it once" instead would require about 4,000 tokens—**this is a difference not only in cost but above all in auditability: a judgement can be checked against an independent criterion, whereas a generation cannot.***

**Complete inventory of human intervention points** (this is the basis for the chapter's auditability; reported truthfully, without abridgement):

| # | Intervention point | Nature | Layer |
|---|---|---|---|
| 1 | Corpus source selection (choosing which corpus sets to include) | Decision | Decision layer |
| 2 | **Human QC found severe paragraph-level Zhuang–Chinese mismatches → semantic alignment rebuilt from scratch (6 iterations)** | **Major decision: changed the pipeline design** | Decision layer |
| 3 | Spot-checking alignment outputs: 69 pairs sampled from 23 non-risk articles; 9 mismatched articles removed | Sampling inspection | Judgment supervision |
| 4 | 5 failed/oversized articles (about 1,224 pairs) deleted outright | Decision | Decision layer |
| 5 | Deleted the Q&A-generation block (6,259 items) and the summarization block (3,409 items), judged to contaminate training | Decision | Decision layer |
| 6 | The writing/continuation data had serious errors; rebuild decided | Decision | Decision layer |
| 7 | Manual re-check of 20–25 sampled items per data block (5 blocks), plus 2 files per whole-document translation | Sampling inspection | Judgment supervision |
| 8 | **Querying za→zh capability → discovered 2 long-document leaks in the test set → clean test set rebuilt** | **Major decision: changed the evaluation conclusions** | Decision layer |
| 9 | Querying the distillation data → line-by-line audit of the three data components involving DeepSeek | Audit | Judgment supervision |
| 10 | Decided not to run a GLM baseline; only the DeepSeek comparison is reported | Decision | Decision layer |
| 11 | Judged Zhuang orthography non-standard; abandoned phonetic-rule-based automatic generation of proper names | Judgment | Decision layer |
| 12 | The constrained-translation strategy was fixed into scripts only after manual testing confirmed its effectiveness | Verification | Judgment supervision |
| 13 | v10 selected among v1–v11 | Decision | Decision layer |
| 14 | Manual review of the lexical-substitution augmentation (the bottleneck is native-speaker judgment, not code) | Review | Judgment supervision |

**At no point is there item-by-item human annotation.** This is both a constraint on the method and the proposition this chapter sets out to test: judgment steps that can be programmatically verified do not need humans, while decision steps involving trade-offs cannot do without them—items 2 and 8 are direct evidence of humans identifying the AI pipeline's blind spots.

---

## 3.3 Stages A–B: Corpus Acquisition and Language Identification

### 3.3.1 Corpus Scale and Cleaning

The training corpus originally consisted of 11 Markdown files (**many documents of the same kind were merged into a single file**). Cleaning is performed by 9 regular-expression rules (removing image links, formulas, bylines, and references, and splitting articles at file headers), and is fully reproducible.

After cleaning, the corpus contains **4,455 documents / 2,502万字 (25.02 million characters)** including whitespace (about 2,189万字 / 21.89 million characters excluding whitespace), comprising 3,411 Zhuang-only documents (1,840万字 / 18.40 million characters), 656 Zhuang–Chinese bilingual documents (425万字 / 4.25 million characters), and 388 Chinese-only documents (238万字 / 2.38 million characters).

### 3.3.2 Why Language Identification Must Use an Agent

The layout convention of this corpus is **Zhuang title + Chinese title + Zhuang body**. This structure defeats statistical criteria. Using the most intuitive statistical method (whole-document CJK character ratio, with thresholds 0.6/0.3), we reproduced the following on a random sample of 200 documents:

> **The detection rate for the Zhuang–Chinese bilingual class is 0/33.** All 33 documents were misclassified as "Zhuang-only".

The reason is that in bilingual articles the Zhuang portion is markedly longer than the Chinese portion, so the whole-document CJK ratio usually falls below 0.3. **With a rule-based method alone, the 656 most valuable parallel documents would all be grouped as monolingual, yielding zero parallel pairs.**

Switching to AI-agent identification (the model emits only a class label, never the body text) and cross-checking against an independent criterion—the language composition of body lines—gave the following results:

| DeepSeek label | Documents | Share of corpus | Agreement with rule criterion (600-document sample) |
|---|---:|---:|---:|
| Zhuang-only | 3,411 | 76.6% | 74.8% |
| **Zhuang–Chinese bilingual** | **656** | **14.7%** | **96.6% (86/89)** |
| Chinese-only | 388 | 8.7% | 48.1% (26/54) |
| Overall | 4,455 | 100% | **75.7% (454/600)** |

*Caveat:* the low agreement for the Chinese-only class stems from the fact that these 388 documents are Zhuang linguistics papers whose body text quotes many Zhuang example sentences, so the class boundary is itself fuzzy; 115 documents in the Zhuang-only class were misclassified as bilingual by the criterion, and manual checking showed all of them to follow the standard "Zhuang body + Chinese title" layout, i.e. the criterion was over-sensitive rather than the model being wrong. This batch of Chinese-only data does not enter core translation training.

**This contrast constitutes one of the chapter's core arguments**: the most attractive naive criterion (overall CJK character ratio) achieves an overall agreement of 84.0% and looks usable, yet it attains a recall of **0%** (0 of 89 detected) on the "Zhuang–Chinese bilingual" class—the only class that yields parallel data. This is not a case of "we did not use rules"; it is a case of rules failing completely at exactly the step where they are needed, with the overall metric conveniently masking that failure.

### 3.3.3 The Role Boundaries of the Agent

Throughout the pipeline the agent **only makes judgements; it does not generate**. In language identification, for example, the model's output is merely a class label; in the alignment step the output is merely paragraph indices and role tags (`z` Zhuang body / `c` Chinese translation / `skip` non-translated content); in the QC step the output is merely a boolean verdict and a list of issues.

This constraint serves three purposes:

1. **Controllable data provenance**: the training targets of the core translation tasks are public texts written by humans and do not depend on teacher-model outputs.
2. **Controllable cost**: for an article averaging 6,474 characters, conventional "read-and-rewrite" processing emits about 4,000+ output tokens, whereas our scheme emits about 40 tokens—**roughly two orders of magnitude fewer output tokens**—and output tokens are what API billing is based on.
3. **Auditability**: judgements can be cross-validated against independent criteria; generations cannot be validated.

---

## 3.4 Stage C: Two-Level Alignment and Quantitative QC

### 3.4.1 Level 1: Punctuation-Based Sentence Splitting

Bilingual articles are characterised by sentence-by-sentence correspondence between Zhuang and Chinese paragraphs and by strictly isomorphic punctuation. Rule-based sentence splitting is implemented accordingly: the language of each line is determined (lines containing Latin letters are Zhuang), Zhuang text is split on `. ! ? ;` and Chinese text on `. 。 ？ ！ ；`, with **decimal-point protection** (no split when both sides are digits, to avoid breaking dates and decimals); sentences are then paired by position, and unequal sentence counts raise a warning for manual review.

This tool was originally preserved only as a compiled executable; we recovered its source code by unpacking and bytecode reconstruction, and checked its logic line by line.

**Boundary**: this step applies only to bilingual articles with regular layout; it is ineffective for loosely parallel texts (different paragraph granularity, different narrative order, omissions), which are handled in 3.4.2.

### 3.4.2 Level 2: Paragraph-Level Semantic Alignment (Six Iterations)

The original implementation split on `\n\n` and paired chunks mechanically by index, producing many mismatches on loosely parallel texts. There are three root causes: differing paragraph granularity (one paragraph against several), differing narrative order (Zhuang first / Chinese second), and content present on one side only (omissions, footnotes, bylines). Quantitatively: among 81 QC-checked articles, **58 had mismatched chunk counts**, and 82.8% of all paragraph data came from these risky articles.

Iteration record of the six schemes (all preserved in code, including the failed ones). Title-anchor aggregation (`_process_title_group.py`) is a whole-document reconstruction step *before* these six rounds, not one of them:

| # | Scheme (file) | Procedure | Result |
|---|---|---|---|
| 1 | `_align_blocks.py` | Thinking off + JSON-mode chunk-level alignment | Failed: the model paired mechanically in index order |
| 2 | `_align_blocks_v2.py` | Chunk summaries + conservative-exclusion prompt | Partially correct, unstable overall |
| 3 | `_align_sentences_batch.py` | Sentence-level alignment agent | Failed: sentence-level alignment unreliable |
| 4 | `_align_dict_sent.py` | Dictionary-driven sentence-level DP (1:1/2:1/1:2/skip) | Key pairs corrected, but global offset (punctuation glued during splitting) |
| 5 | `_align_dict_block.py` | Dictionary-driven chunk-level DP | Key pairs corrected, but many skips and large content loss |
| 6 | `_align_think.py` / `_align_think_batch.py` | **Thinking on + semantic linking + conservative exclusion** | **Successful: 53 of the 58 risky articles aligned, yielding 2,333 pairs** |

**QC and the final funnel (read by stage; do not splice different denominators into one funnel):**

- **Initial mechanical chunking (abandoned)**: 656 articles produced **1,199** QC issues in total; this batch never entered the final training set. The 1,199 is *not* the stage before 2,680—that cache contains at most 1,245 candidate pairs.
- **Semantic reconstruction**: 53 of the 58 risky articles aligned, yielding **2,333 pairs**; the other 5 (3 failures + 2 oversized, about 1,224 pairs) were deleted by user decision.
- **Non-risk QC**: spot-checking 69 pairs from the 23 articles whose chunk counts agreed **found 20 erroneous pairs (29%)**; only the 14 articles with entirely correct samples were kept (**347 pairs**), and 9 articles (**285 pairs**) were discarded.
- **Final usable data**: **2,333 + 347 = 2,680 pairs** (`train_data/03_整篇翻译/article_seg_ZW2ZY.jsonl`).

The methodological significance is twofold: **an automated pipeline must build in quantitative QC**, and **denominators from different stages must not be mixed**—splicing an abandoned stage’s removal count onto the final retained count creates a funnel that looks complete but never existed.

---

## 3.5 Stage D: Data Construction

### 3.5.1 Constrained Translation (Dictionary Matching + Lexical Injection)

Words in each sentence are matched against a trusted dictionary and injected into the prompt as references. This strategy was validated by manual testing in the project's early phase and later frozen into a purely code-based construction procedure. It yields 12,565 items in each direction.

### 3.5.2 Lexical-Substitution Augmentation: Method and Boundaries

Word-level substitution is a standard means of data augmentation for low-resource languages, resting on the assumption that replacing one word in a sentence without altering its syntactic structure yields a new valid example. This section reports our test of that assumption on Zhuang–Chinese parallel corpora, **with the emphasis on methodological boundaries rather than output volume**.

**Scope is restricted to simple sentences.** The criteria are 5–30 characters, at most one comma, no semicolons, colons, enumeration commas, parentheses, quotation marks, book-title marks, and no connectives. The rationale is that synonym substitution alters only one lexical slot, and the more complex the sentence structure, the less reliable the assumption that "the result remains valid after substitution". This restriction is consistent with existing low-resource augmentation literature.

**Reliability differs sharply between the two directions.** We distinguish synonym substitution from antonym substitution, which differ in their semantic nature:

- **Synonym substitution changes only the form of expression, not the semantic truth value**; in principle the sentence still expresses the same proposition after substitution;
- **Antonym substitution changes the semantic truth value**; it requires not only that the new sentence be well-formed but that it remain natural under an inverted meaning.

Empirical results bear out this distinction. Synonym substitution reliably yields usable examples on simple sentences, whereas antonym substitution, even with the replacement position strictly constrained, produces examples that are overwhelmingly semantically invalid—for instance, "safe production" becomes "dangerous production", "win a victory" becomes "suffer a defeat", and "elevated to a national strategy" becomes "lowered to a national strategy". These sentences are grammatically intact but would never occur in real usage. **We therefore judge antonym substitution to be a method unsuited to real corpora, rather than an engineering problem that needs further hyperparameter tuning.**

**A counter-intuitive implementation finding: one should substitute on the low-resource side, not the high-resource side.** Intuitively, substituting on the Chinese side is more natural (Chinese word segmentation is mature and synonym resources are rich), but our experiments show that the acceptability of Chinese collocations depends on semantics, not statistics alone: even when the replacement word occurs in the target corpus and both bigrams adjacent to the replacement point occur in the corpus, collocation errors such as "strengthen ecological civilisation construction → enhance ecological civilisation construction" still arise.

When substitution is moved to the Zhuang side while the Chinese side is left untouched, the problem disappears. The reason is that the Zhuang–Chinese dictionary explicitly marks synonymy for a large number of entries ("synonym: X"); when two Zhuang words are declared synonymous by the dictionary, the original Chinese sentence remains valid for the new Zhuang sentence—**acceptability is guaranteed directly by the dictionary's synonymy declaration, without any additional statistical validation**. This finding transfers to other dictionary-rich high-resource/low-resource settings.

**One point that must be conceded methodologically: the real difficulty in this step is not the code but the manual review.** The substitution rules themselves are not complicated, but whether each output is valid ultimately requires native-speaker judgement—especially the sense assignment of polysemous words in context. In our implementation we use "anchoring the sense to the Chinese original" to reduce the mis-substitution rate (the sense of the Zhuang word in the sentence must be explicable by a word that actually occurs in the Chinese original; simultaneous hits on multiple senses are treated as ambiguity and skipped), but this can only reduce errors, not replace manual confirmation.

We therefore treat it as follows: **this chapter records it as a methodological exploration and does not claim it as a contribution**; augmented samples account for a very small share of the training data and have no substantive effect on the main conclusions. To turn it into a claimable contribution, future work would need to supply the scale and consistency of manual review, not more elaborate rules.

### 3.5.3 Curriculum Reordering: Vocabulary → Short Sentences → Medium Sentences → Long Sentences (Historical Background, Not a Method of the Current Stage)

Following the natural order hypothesis from second-language acquisition, the training data can be divided into four levels by answer length and concatenated in order:

| Level | Items | Answer characters | Main content |
|---|---:|---:|---|
| 1 Vocabulary | 86,028 | 6,409,791 | Dictionary 76,351 + short-answer sentence pairs |
| 2 Short sentences | 15,900 | 1,651,684 | Constrained-translation short sentences 13,495 |
| 3 Medium sentences | 16,163 | 4,172,602 | Medium-sentence translation + paragraphs |
| 4 Long sentences | 31,247 | 27,148,117 | Distilled long texts + writing/continuation + full documents |
| **Total** | **149,338** | **39,382,194** | Includes 114 synonym/antonym augmentation items; without augmentation **149,224** |

**Three things that must be stated explicitly** (otherwise reviewers will reject the claim outright):

1. **The current stage does not use this order.** Checking the level sequence of v10's actual training data (2,096 items), the first 20 are
   `2,2,2,3,3,4,4,1,4,2,3,3,3,1,2,1,1,4,3,3`, with **739/2,095 inversions—entirely random**.
   "Curriculum order" is therefore not part of the current training method.
2. **The order serves data organisation only.** The `curriculum/` scripts are retained as sorting tools, and the four level files facilitate difficulty-stratified sampling,
   but the claim "train in this order" has **no controlled comparison whatsoever** in the current stage.
3. **The prototype-period (2023–2024) observation is not reproducible.** Notes at the time recorded "loss falling from 1.1 to 0.42", but data volume, step count, and hyperparameters all differed,
   and the scripts, logs, and intermediate artefacts were never archived. **It must not be cited as a recomputable number.**

**Positioning in the paper**: this section can only be presented as **historical background and methodological reflection**—"data ordering may affect fit-ability" is a hypothesis worth testing later with controlled experiments, not a contribution this work has established. The earlier wording—"frozen into a reproducible construction step, convertible into a single-variable ablation"—has been removed.

### 3.5.4 Data Composition and Provenance

| Category | Items | Share | Answer source |
|---|---:|---:|---|
| Dictionary (bidirectional) | 76,351 | 51.1% | Human dictionary |
| Constrained translation (human parallel) | 25,130 | 16.8% | Human parallel corpus |
| Constrained translation (distillation supplement) | 30,882 | 20.7% | Half model-generated Chinese, half human Zhuang originals |
| Full-document/paragraph translation | 4,743 | 3.2% | Human parallel corpus |
| Writing/continuation | 12,118 | 8.1% | Human original text |
| Lexical-substitution augmentation | 114 | 0.1% | Synonym 111 + antonym 3; substitution on the Zhuang side, Chinese = human original |

**Report the definitions separately:** model-free samples are 79.3% (118,342/149,224); human answers across the full pool are 89.7% (133,783/149,224); model-generated answers are 10.3% (15,441/149,224). Distillation files account for 20.7% at file level; the model-generated half accounts for 9.26% of the base mix (v1) sample, while both distillation files together account for 18.5%. v9–v11 are continued-training rounds and their direct training set contains no distillation samples.

---

## 3.6 Stage E: Training and Evaluation

Base model Qwen3.5-9B, QLoRA fine-tuning, iterations v1–v11, with v10 finally selected. See Chapter 4 for the detailed configuration.

Evaluation uses two lines:

**Main table (external benchmark)**: ZhuangBench's 200 items, reduced to **164 items** after substring-level decontamination on the Zhuang side.
(A two-sided decontamination sensitivity analysis was also run: removing items that hit on the Chinese side as well leaves 135 items, with conclusions unchanged; see 3.6.1.)

![Figure 2 Decontamination funnel](figs/fig2_decontamination.png)

*Figure 2: ZhuangBench decontamination. The main table uses the Zhuang-side substring criterion (36 items removed → 164 items); requiring both the Zhuang and Chinese sides to be clean leaves 135 items, used only for sensitivity analysis. **Zhuang-side** contamination is confined entirely to the easy split (36/75 = 48%), with 0 in medium/hard; under **two-sided** counting, medium has 1 Chinese-reference leak (easy 64, medium 1). All results are therefore also broken down by difficulty.*

| Chinese→Zhuang (chrF) | Strict prompt | Plain prompt |
|---|---:|---:|
| **v10 (this work)** | — | **60.17** |
| DeepSeek-v4-flash | 40.40 | 35.66 |
| GLM-5.3-flash | — | 40.65 |
| Qwen3.8-flash | 21.81 | 20.16 |
| MiMo-v2.6-flash | — | 9.81 |

In the Chinese→Zhuang direction v10 leads on all three difficulty splits (each against the best-scoring plain-prompt baseline in that split; paired bootstrap p<0.001 for all three): medium **+20.61**, hard **+19.81**, easy **+16.00**; BLEU 28.95 vs DeepSeek 10.82 (2.7×, tokenize=13a).

| Zhuang→Chinese (chrF, 164 clean items) | Plain prompt | Strict prompt |
|---|---:|---:|
| DeepSeek-v4-flash | 40.50 | **41.92** |
| GLM-5.3-flash | 40.45 | — |
| v10 (this work) | 40.03 | — |
| MiMo-v2.6-flash | 9.48 | 28.05 |
| Qwen3.8-flash | 6.31 | 16.92 |

In the Zhuang→Chinese direction, **no significant difference was detected** among v10, DeepSeek, and GLM (paired bootstrap with 10,000 resamples; all pairwise 95% confidence intervals cross 0; minimum detectable effect (MDE) approximately 3.76–3.79 chrF).

**Broken down by difficulty the trends are opposed: against plain opponents, v10 leads by +6.16 on easy (95% CI [−1.54, +13.69], p=0.105), trails by −3.53 on medium ([−7.23, +0.23], p=0.069), and trails by −1.79 on hard ([−5.39, +1.68], p=0.314); all three confidence intervals cross 0. Against the stronger DeepSeek strict condition, however, medium is −5.25 (95% CI [−8.86, −1.68], p=0.005), a significant deficit; easy is +6.54 (p=0.097) and hard −1.67 (p=0.365). The claim should therefore be 'no overall difference detected, but a significant medium-split deficit against strict', not 'no split is significant'.**

> *Note (definition):* the differences above are differences in **mean sentence-level chrF**; the main table reports **corpus-level chrF**. The two can have opposite signs (corpus-level v10 40.03 < DS 40.50, while the sentence-level mean difference is +0.19); this is normal, and the definition must be stated when citing these figures. **A corpus-level paired bootstrap was also run (recomputing corpus chrF after each resample): v10 − DeepSeek = −0.47 [−2.81, +2.01], p=0.696, in one-to-one correspondence with the main-table readings, and likewise judged to show no significant difference.**

**Power boundary that must be reported alongside**: for the 161 shared items, the minimum detectable effect (80% power, α=.05, two-tailed) is about **3.80 chrF**. Differences smaller than this cannot be reliably detected at this sample size. What this section claims is therefore "no difference could be demonstrated", not "equivalence has been demonstrated"; the latter requires an equivalence test (TOST) or a pre-specified margin.

**Three boundaries that must be reported together with the main table**:

1. **Consistent definition**: decontamination uses the substring-level criterion (the Zhuang source counts as contamination if it appears as a fragment in any training text), removing **36 items and keeping 164**. The sensitivity result under the two-sided criterion (a hit on either the Zhuang or the Chinese side) is also reported, removing 65 items and keeping 135, with conclusions unchanged in direction. Historical definitions such as 28/172 and 32/168 must not be mixed in.
2. **No significant difference was detected for either metric in the Zhuang→Chinese direction**: BLEU 46.06 vs DeepSeek 45.89 (tokenize=zh), chrF 40.03 vs 40.50. Against the plain condition p=0.886; the additional comparison against the strict condition gives −1.07 (95% CI [−3.69, +1.62], p=0.42), likewise not significant. **This must not be written as an equivalence claim; the only permissible formulation is that no significant difference was detected.**
3. **Prompt sensitivity**: MiMo differs by nearly 3× between the two prompt conditions in Zhuang→Chinese (9.48 vs 28.05), so both conditions must be reported; reporting only the favourable one is not allowed.

**Secondary table (in-house test set)**: 226 Zhuang→Chinese items with human references and 100 Chinese→Zhuang items on the same topics (public versions: 222/98, with 4/2 items withheld for privacy), provided as a supplement and not used as a basis for claims.

> For a systematic summary of the seven evaluation pitfalls, see §5.4.

---

## 3.7 Contributions and Boundaries of This Chapter

### Contributions

1. **A complete human-guided, judgment-layer-automated low-resource data-engineering pipeline**, going from 4,455 raw documents to 149,224 training items (+114 augmentation = 149,338), reproducible end to end (**213 scripts (~27,900 lines; counting rule in Appendix B)**, excluding snapshot backups and figure scripts). All **14** human interventions are listed item by item, classified as decision layer vs judgment supervision (§3.2), with no item-level human annotation anywhere; the data-construction judgment layer involves no native-speaker participation, while the native-speaker evaluation of model translation quality has not yet been completed under the protocol of §5.5.6.
2. **One piece of quantitative evidence**: the naive rule (overall CJK ratio) attains a recall of **0% (0/89)** on the Zhuang–Chinese bilingual class at the critical step, whereas the structural criterion (language composition of body lines) reaches **96.6% (86/89)**. Note that this 96.6% is **the agreement rate between two automatic criteria**, with the agent's labels rather than a human gold standard as the reference, and that the structural criterion's precision is only **37.6%** (of 229 documents judged bilingual, only 86 are correct; 115 Zhuang-only and 28 Chinese-only documents were misclassified as bilingual)—so it shows only that "rule-first approaches fail completely at the step where they are most needed", and must not be read as "the agent's accuracy is 97%".
3. **A reproducible negative result**: agreement in chunk counts is not a valid proxy for pairing quality (29% spot-check error rate), and automated pipelines must build in quantitative QC.
4. **A transferable methodological finding**: lexical augmentation should substitute on the low-resource side rather than the high-resource side—acceptability can be guaranteed directly by the dictionary's synonymy declarations, whereas collocation acceptability on the high-resource side cannot be safeguarded by statistical validation. This finding is presented as methodological discussion, not as a data contribution.

### Boundaries

1. **Human evaluation of model quality is ongoing** (see §5.5.6). The data-construction steps in this chapter do not themselves require item-by-item native-speaker annotation—the judgement tasks are performed by agents and backed by programmatic checks; but "whether the model translates well" must be judged by native speakers, and that evaluation, following the Ref-Anchor-MQM protocol, is in progress, with results to be added.
2. **Classification accuracy is reported as agreement with a rule-based criterion, not against a human gold standard.** Upgrading it to precision/recall would require a manual pass over a sample.
3. **Single language, single model scale.** Whether the conclusions transfer to other low-resource languages is unverified.
4. **The output of lexical-substitution augmentation is very small** and has no substantive effect on the main conclusions. Its real bottleneck is manual review rather than programmatic implementation, so this chapter treats it as a methodological exploration and makes no data-contribution claim for it.

---

[^1]: Zhang, C., Liu, X., Lin, J., & Feng, Y. (2024). Teaching Large Language Models an Unseen Language on the Fly. Findings of ACL 2024, 8783–8800. DOI: 10.18653/v1/2024.findings-acl.519
