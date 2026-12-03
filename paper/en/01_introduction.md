# Human-Feedback-Driven Agentic Data Engineering for Zhuang–Chinese Translation

> **Synchronization note**: This English version is an extended working translation. Where its section structure or reported numbers differ from the Chinese canonical (`论文_中文全稿_2026-11-03.md`), the Chinese canonical prevails.


## Abstract

Zhuang, spoken by roughly 16 million people, is still treated by public benchmarks as a language that no large model supports. The binding constraint is not a shortage of speakers but of people who command the written script: human-written Zhuang–Chinese text exists, yet it was not produced for parallel-corpus construction, and turning it into auditable training data requires many judgments that each demand Zhuang literacy, at a unit cost that does not scale. Existing low-resource data engineering is largely unauditable, and choices about normalization, decontamination, and metric aggregation can reverse conclusions. We propose a data-engineering paradigm that separates judgment from generation: AI performs only cross-verifiable judgments (language identification, alignment, quality control), emitting labels or booleans; core training targets are anchored to human text; and key trade-offs remain human decisions, documented as 14 interventions. From 4,455 source documents and two reference dictionaries we build 149,224 training items and fine-tune Qwen3.5-9B with QLoRA on a single 24GB GPU. On the 164-item decontaminated ZhuangBench subset, the 9B model reaches 28.95 BLEU / 60.17 chrF for Chinese→Zhuang, significantly above the best-scoring API baseline (chrF 60.17 vs 40.65), while Zhuang→Chinese overall shows no detectable difference from API models. A clean single-run 70K model improves Chinese→Zhuang to 34.72/62.76 (+2.59 chrF, p=0.011), showing that the earlier “20K saturation” was a measurement failure, not a capability ceiling. In settings without a reliable teacher, progress depends as much on auditable data construction and evaluation as on model scale. We release evaluation code, predictions, test sets, and the full list of negative results.

**Keywords**: extremely low-resource machine translation; Zhuang; data engineering; separating judgment from generation; evaluation contamination; auditable AI

---

# Chapter 1 Introduction


---

## 1.1 A language with tens of millions of speakers that is "invisible" in the AI world

Zhuang is the minority language with the largest speaker population in China. According to the Seventh National Population Census (2020), the Zhuang population nationwide is **1,957万 (19.57 million)**, of whom **1,572万 (15.72 million)** live in Guangxi (31.36% of Guangxi's resident population); the commonly cited estimate for native speakers of Zhuang is on the order of **1,600万 (16 million)** (Ethnologue, 2007). Written Zhuang is one of the four minority scripts printed on Renminbi banknotes; it has a statutory orthography approved by the State Council for promotion, radio broadcasting, and a bilingual education system (State Council, *Zhuang Orthography Scheme*, 1957).

> **Note on measurement**: The census enumerates "ethnic affiliation" rather than "language use", and the two are not equivalent—a considerable proportion of urban Zhuang residents use Chinese in daily life.
> A 2009 sample survey also reported that "more than 1,800万 (18 million) people in Guangxi use Zhuang", but this figure exceeds the total Zhuang population of Guangxi in 2020;
> its basis is therefore doubtful, and this work **does not adopt it**. Adopting the conservative estimate of 1,600万 (16 million) does not affect the argument: this scale already suffices to place the language in the category of "numerous speakers, digital absence".

By any conventional measure, this should not be a "low-resource language".

Yet in the landscape of large models it barely exists. When constructing ZhuangBench (Zhang et al., Findings of ACL 2024), the authors judged Zhuang to be "**a language that no current large model supports**": under direct prompting, GPT-4 achieves a Chinese→Zhuang BLEU of **0.0** and a Zhuang→Chinese BLEU of 1.4; even mT5-large, which was specifically adapted for multilingual use, reaches only 1.1 BLEU on Chinese→Zhuang.

This is not an isolated case but a quantified structural phenomenon. Khanna and coauthors (arXiv:2510.11557, 2025) classify the world's 7,613 languages along two dimensions, "population vitality" and "digital presence", and find that about **2,000 of them (27%) are "Invisible Giants"—languages with millions of speakers whose digital presence is close to zero**. Zhuang is a typical instance of this class: its speaker population ranks among the largest in the world, while its digital footprint is negligible. Microsoft's public statement in April 2026 supplies a more direct order of magnitude: of the more than 7,000 spoken languages worldwide, **fewer than 100** have enough digital presence to influence AI systems; and according to the Korea Institute for International Economic Policy (KIEP, 2026-07), **only about 400 languages possess digital data resources usable for AI training**.

In other words: **the problem is not that no one speaks this language, but that no one has "digitised" it.**

### 1.1.1 The current state of Zhuang translation capability

Information processing for Zhuang did not start late, but publicly available results are limited. According to a survey by the Chinese Information Processing Society of China (CIPS), industry and sectoral institutions successively launched Chinese–Zhuang neural machine translation and speech translation systems between 2017 and 2018. According to the technical analysis in that survey, the limited effectiveness of these systems has three structural causes:

- **Corpora are small and sparse.** The standard Zhuang orthography was only promoted from 1982 onwards; the available texts are mainly official translation documents—limited in scale and narrow in domain.
- **Dialect divergence is large.** Zhuang has 13 dialect areas, with Wuming as the standard pronunciation; standard Zhuang alone cannot cover real usage scenarios.
- **There is no mature toolchain.** Segmentation, part-of-speech tagging, and syntactic parsing—in infrastructure that is "free" for high-resource languages—must be built from scratch for Zhuang.

By 2026, general-purpose large models do "speak a little" Zhuang, but remain visibly short of usability. Our own measurements on the same benchmark illustrate this "usable but unstable" state: under plain prompting, DeepSeek-v4-flash reaches 10.82 BLEU / 35.66 chrF on Chinese→Zhuang—an order-of-magnitude improvement over GPT-4's zero-shot—but **of its 200 outputs, 22 are truncated and 20 carry non-target-language material** (digits, English, or Chinese). In other words, the model can emit Zhuang words, yet cannot yet stably "write a passage" in Zhuang.

This is the starting point this paper faces: **for a language with speakers on the order of 16 million, what is missing is not speakers but data; and the reason data is missing is not that nobody is willing, but that "making data" is itself too hard.**

### 1.1.2 Why it is hard—two of the three preconditions are missing

There are three mainstream routes to machine translation for low-resource languages, each with a hard precondition (details in Chapter 2):

| Route | Typical practice | Precondition |
|---|---|---|
| Continued pretraining + fine-tuning | Continued pretraining on monolingual corpora, then SFT with a small parallel corpus | Requires a certain scale of **monolingual** corpora |
| Data synthesis (back-translation / distillation) | Using a strong model to translate monolingual corpora into pseudo-parallel data | Requires a **sufficiently strong teacher model** |
| Prompt-based in-context learning | Stuffing dictionaries, examples, and grammar rules into the prompt | Requires a **usable linguistic resource pack** |

Zhuang's situation is this: monolingual corpora have accumulated to a degree (public web text and project-built corpora), but the **teacher model is weak** (general models are near-defunct zero-shot, and data generated with it inherits its errors together with them), and the **linguistic resource pack is incomplete** (there is no public syntactic treebank; dictionaries exist in published versions but lack structured electronic formats).

That leaves only one route: **build the training data yourself, out of the raw corpora.** That is data engineering.

And this is precisely the step widely acknowledged as hardest to automate. In a 2026 discussion of recursive self-improvement (RSI), MIT's Solar-Lezama offered the judgment that most of the work of improving models today is data collection—paying people to produce and judge training outputs, or building pipelines that generate data automatically—**and that such tasks resist automation precisely because they require humans to identify the blind spots and limitations of existing models** (*Is Recursive Self-Improvement Really Here?*, CACM, 2026-11; online 2026-10-15).

A language with no large-scale annotation workforce and no ready-made pipelines must build its own data; and data building is a task the field holds must keep humans in the loop. **This paper works precisely on this contradiction.**

---

## 1.2 Our claim: linguistically-guided agentic data engineering

The claim of this paper is a **division-of-labor proposition**, not a "fully automatic" proposition: data engineering on an extremely low-resource language should not pursue the absence of humans, but should split the work explicitly into three layers, assigning each layer to the party best suited to it.

And this division rests on a premise that is easily overlooked: **the agent can make judgments only because linguistics has first defined "what counts as correct."** Language identification rests on Zhuang orthography and the structural difference between Zhuang and Chinese scripts (implemented as a line-level language-composition criterion); constrained translation rests on dictionary semantics (dictionary matches injected into the prompt as references); alignment and quality control rest on enumerable, cross-checkable error types (mismatches, omissions, injected footnotes). **Linguistics supplies the criteria; the agent supplies the throughput—AI is the auxiliary executor, and linguistic knowledge is the core asset of this method** (its engineered forms are in §1.4.1 and throughout Chapter 3). We call this pattern **linguistically-guided agentic data engineering** (the concrete content of "human guidance" being linguistic knowledge and human decisions).

| Layer | Who performs it | Rationale |
|---|---|---|
| **Judgment layer** (classification / alignment / quality control) | LLM agents execute it automatically; outputs are only labels / indices / booleans | The criteria for judgment themselves come from linguistic knowledge (orthography, script structure, dictionaries); judgment outputs can be cross-checked against independent criteria; output tokens are ~two orders of magnitude lower than "rewrite it once" |
| **Generation layer** (training-target text) | Anchored to human-written public text; controlled distillation accounts for only 10.3% and is reported as such | A student model's capability ceiling is fixed by its training targets: train on model translations and the ceiling becomes the teacher |
| **Decision layer** (source selection, deletion, trade-offs, model selection) | Entirely human—14 interventions across the project, 2 of which corrected blind spots of the AI pipeline | Identifying blind spots of existing systems is precisely what current AI is least reliable at (Solar-Lezama, CACM 2026) |

**Academic positioning**: this claim shares its root with the "high-quality data + small parameter count matches large models" line represented by Seed-X (ByteDance, arXiv:2507.13618), but its preconditions differ—Seed-X covers 28 languages, all with abundant corpora and reliable base models, whereas Zhuang has neither, and the teacher model itself is unreliable. This paper therefore studies the situation that line does not cover: **when the teacher is unavailable, how human linguistic knowledge and human decisions substitute for the teacher, constraining agents into reliable data engineers.** The two routes' key assets differ: Seed-X's assets are data scale and compute; this work's asset is linguistic knowledge—bidirectional dictionary entries (the construction basis of the dictionary and constrained-translation data) and Zhuang orthography/script-structure knowledge (the language-identification criteria)—which fills the judgment gap left by the absent teacher. Relatedly, the original ZhuangBench paper concluded, from training-free experiments, that in-context learning "approaches or even exceeds small-model fine-tuning"; this paper provides a numerical comparison of the fine-tuning route on the same benchmark (Chinese→Zhuang BLEU 16.4 → 28.95), a direct test of that judgment (boundaries in 4.6.3). An earlier prototype (2024–2025, Qwen2.5-7B + QLoRA) reached 6.73 BLEU / 38.15 chrF on the same benchmark: it entered the training-free range but did not exceed its best BLEU.

Concretely, the questions the model is asked are **judgment** questions:

- Is the body of this document Zhuang, Chinese, or alternating Zhuang–Chinese? (classification)
- Are these two paragraphs mutual translations? (alignment)
- Does this translation contain omissions, mismatches, or grammatical errors? (quality control)
- After normalization, is this title another instalment of the same serial? (aggregation)

What the model is **not allowed** to do: translate Zhuang into Chinese and then use that translation as a training target.

> **One point that must be stated precisely**: the teacher model did contribute one form of **source-sentence** generation—among the 15,441 Chinese→Zhuang samples of `distill_trans_ZY2ZW`, the Chinese source sentences were generated by DeepSeek while the Zhuang answers are human originals. But **the training targets (the answers) remain human text**. The accurate statement is therefore "the teacher contributes no training target", not "the teacher contributes not a single character". The effect of this 10.3% of the data on the results has **not been ablated** (see 5.5.4).

This distinction is not pedantry; it has testable consequences. If the training targets are teacher-generated, the 9B student model's output distribution is bounded by the teacher—it can at best approximate the teacher, and may fall short because of learning loss. Our core translation data, by contrast, takes all its answers from human-written texts rather than from model output. **The teacher model contributes only the judgment of "are these two a pair", and not a single character of translation.**

Under this division-of-labor principle we built a complete chain:

```
4,455 raw documents (25.02 million characters)
  ↓ LLM classification (emits only a class label, never body text)
Zhuang-only 3,411 / Zhuang–Chinese bilingual 656 / Chinese-only 388
  ↓ Title-anchor aggregation + semantic alignment (6 iterations); abandoned mechanical batch: 1,199 issues; semantic rebuild 2,333 + non-risk 347 = 2,680 pairs
  ↓ Pure-code construction (five task classes entering final data; two scripts deleted; 4 task directories) + controlled distillation supplement
149,224 training items (+114 augmented = 149,338)
  ↓ Qwen3.5-9B + QLoRA (v1→v11, 11 incremental rounds)
v10 (final selection)
  ↓ ZhuangBench external benchmark (164 decontaminated items)
Chinese→Zhuang chrF 60.17 / BLEU 28.95; Zhuang→Chinese chrF 40.03 / BLEU 46.06
```

**Measured results of this work**:

- **Chinese→Zhuang**: v10 reaches chrF **60.17**, leading the best-scoring plain API comparator GLM (40.65) by **19.19 points** (paired sentence-level chrF mean difference, 95% CI [17.07, 21.41], p<0.001) and DeepSeek (35.66) by 24.22 points; BLEU 28.95, i.e., 2.7× DeepSeek (10.82). All three difficulty tiers lead significantly (measured bootstrap in 4.3.1).
- **Zhuang→Chinese**: **no significant difference detected** against DeepSeek (40.03 vs 40.50) and GLM (40.45) (p=0.886 / 0.597, MDE 3.76–3.81 chrF). It must be stated that "no detected difference" is not "equivalence"; at this sample size, differences below 3.8 points cannot be detected.
- **Numerical comparison with published results**: on ZhuangBench, Table 1 of the original paper reports maxima of 16.4 BLEU / 45.1 chrF for Qwen-72B-chat + DiPMT++ (Chinese→Zhuang) and 31.9 BLEU / 29.1 chrF for GPT-4 + DiPMT++ (Zhuang→Chinese); this work scores 32.20 and 47.06 on the full 200 items, and **28.95 and 46.06** under the stricter **164-item** protocol. To our knowledge (ACL Anthology + arXiv cs.CL, as of 2026-10), no other public work reports absolute scores on this benchmark. Comparison boundaries are given in 4.6.3.
- **Extent of human involvement**: the full pipeline comprises **213 scripts (~27,900 lines; counting rule in Appendix B)** (excluding snapshot backups and plotting scripts), of which 39 root-directory scripts call LLM APIs directly. Human involvement totals **14 interventions** (corpus source selection; human QC discovering severe paragraph-level mismatches and triggering a full realignment; correction of test-set leakage; data-block deletions; model selection; etc.), of which 2 corrected blind spots of the AI pipeline; the complete list, with the nature of each item, is given in 3.2. **Not one of them is item-level human annotation.**

The chain also left behind **7 failed experiments** (self-produced back-translation, continued monolingual pretraining, vocabulary injection, retrieval augmentation and reranking, antonym substitution, mechanical paragraph pairing, training-format drift), each with reproducible numbers and located root causes. In the field of low-resource languages, **failure records are scarcer than successes**; we treat them as an equally important output.

---

## 1.3 Main contributions

**C1 | A complete instance of human-guided agentic data engineering for an "invisible giant" language.**
On an extremely low-resource language with no large-scale annotation workforce, no off-the-shelf NLP toolchain, and no strong teacher model, we built 149,224 training items from public web text (4,455 documents / 25.02 million characters), reproducible end to end (213 scripts (~27,900 lines; counting rule in Appendix B)). This is a long-cycle instance of the paradigm of "agentic data engineering" (arXiv:2605.30407, formalized in 2026) on **a real language, with noisy real-world text, against a public external benchmark**; unlike existing instances, this work also reports a complete inventory of the human–AI division of labor (14 human interventions, §3.2). Its core asset is not compute but linguistic knowledge: a bidirectional dictionary and Zhuang orthography/script-structure knowledge are engineered into pipeline criteria (dictionary → dictionary data and constrained translation; orthography → language-identification criteria), each with a reproducible script.

> **Qualification**: to our knowledge (ACL Anthology + arXiv cs.CL, as of 2026-10), no comparable instance of this scale exists; however, we searched only English-language literature and major venues, and cannot rule out similar work in other language communities. Any "first"-type wording must be re-confirmed by a fresh search before the final version.

**C2 | The principle of separating judgment from generation, and its testable consequence.**
Training targets in the core construction tasks are 100% human text; across the full pool, model-free samples account for **79.3%** (118,342/149,224), human answers for **89.7%** (133,783/149,224), and model-generated answers for **10.3%** (15,441/149,224). In the core Chinese→Zhuang construction tasks the model only judges and never produces translations. Across the full pool, however, 10.3% of supplementary translation targets are model-generated, so this paper claims only that the core capability direction does not rely on model-generated answers—not that the whole pool is model-free. The 9B student exceeds DeepSeek’s plain prompt by 24.22 chrF (sentence-level mean; corpus-level 24.51) on Chinese→Zhuang; this is correlational evidence and cannot establish the provenance of the targets, since the distillation-share ablation was not run. (Honest qualification: the controlled ablation of the distillation share, 0% vs 20.7% of files—of which model-generated answers are 10.3%—has **not** been run; see §5.5.4; this contribution is claimed as "principle + qualitative consequence", without quantifying its independent share.) In a controlled prompt-side probe, injecting 112 syntax rules raised DeepSeek's Chinese→Zhuang chrF by +4.97 (sentence-level +4.32, 95% CI [+1.71, +6.99]), whereas the fine-tuned v10 collapsed into repetition—in this prompt format, linguistic knowledge injected on the data side left no further gain from prompt-side injection after fine-tuning (a single-model observation, not a general conclusion).

**C3 | Re-examining the judgment that "training-free approaches approach fine-tuning of small models".**
The original ZhuangBench paper, fine-tuning Llama-2-7B (6.5 BLEU on Chinese→Zhuang), concluded that "training-free methods approach or even exceed small-model fine-tuning". Under this work's data scale (149,224 items) and 9B base, QLoRA fine-tuning reaches 28.95 BLEU on Chinese→Zhuang, **1.77×** the original paper's best training-free result (Qwen-72B-chat + DiPMT++, 16.4 BLEU; 164 items here vs 200 items in the original paper—not the same denominator). Qualification: the two sides differ in data scale, base model, and training budget, so this is a "comparison of attainable scores of two routes on the same benchmark", not "a comparison of methods under equal conditions" (boundaries in 4.6.3). An earlier prototype (2024–2025, Qwen2.5-7B + QLoRA) reached 6.73 BLEU / 38.15 chrF on the same benchmark: it entered the training-free range but did not exceed its best BLEU.

**C4 | Data efficiency and measurement boundaries in extremely low-resource translation (empirical).**
The clean rerun shows that single-run training continues to benefit from 5K to 70K items. At 70K, Chinese→Zhuang reaches **34.72 BLEU / 62.76 chrF**, significantly above v10 (corpus chrF difference +2.59, 95% CI [+0.58, +4.80], p=0.011); Zhuang→Chinese reaches 45.90 / 39.67 and shows no detected difference from v10 (p=0.766). 70K is the best tested point in this grid, not an upper bound; 20K→70K still gains +7.57 chrF, so it cannot be called sufficient or saturated; 100K/140K were not tested. The invalidation of the earlier "20K saturation / threefold recipe advantage / single-arm ≤4.5" claim also shows that thinking output, truncation, and adapter-loading failures can reverse a conclusion, so auditable evaluation belongs to the data-engineering paradigm itself.

**Observational output (not counted among the core claims; see §5.7).**
We record three corpus observations: reproducible instances of the name `Vugungh`, inconsistent word-boundary joining, and typological contrasts in word order, classifiers, and loanword strata. The earlier claim that `Vugungh` denotes four distinct referents is not supported by the current corpus and has been removed.

## 1.4 A transferable low-resource methodology

The value of this work is not confined to the single matter of Chinese–Zhuang translation. What it offers is a **methodological template**: linguistic knowledge as the core asset, human decisions as the architecture, and LLM agents as auxiliary executors, doing data engineering for low-resource languages. Its spillover operates on four levels.

### 1.4.1 For linguistics: from "studying a language" to "building infrastructure for it"

Traditional linguistic research produces descriptions (grammars, dictionaries, corpora) that serve people. This paper demonstrates the feasibility of another path: **converting linguistic research into executable decision rules, letting machines take over data curation, and thereby liberating linguists from "line-by-line proofreading".**

Concretely, this paper engineers two kinds of linguistic knowledge into pipeline components: **first, lexicographic resources**—the bidirectional Zhuang–Chinese dictionary entries (23,968 / 52,383), which are both the entire source of the dictionary training data and the match library for reference words injected into constrained-translation prompts (scripts `_build_dict_data.py` and `_build_constraint_translation.py`, pure code, reproducible); **second, scriptological knowledge**—the orthography of standard Zhuang and the structural difference between Zhuang and Chinese scripts, implemented as a structural criterion for language identification (line-level language composition; ablation evidence in §3.3.2). Two further linguistic assets are stated with their boundaries: the **292 annotated grammar rules** (126 from teaching materials + 166 from published papers) are open-sourced with the repository but **did not participate in this stage's data construction**; their only experimental use was a grammar-arm experiment of the reranker, which yielded a negative result (see the negative-results list in Chapter 4); the **official terminology (2,655 entries)** likewise yielded a negative result in the vocabulary-injection experiment (both this model and the comparator degraded after injection).

This idea is homologous to—but follows the opposite path from—a new 2026 direction. HYGRAM (Christian, Findings of ACL 2026) uses typological priors + Bayesian inference + LLMs to generate **grammar-teaching materials**, serving classroom instruction for endangered languages; a Field Matters 2026 work uses "neural sequence labeling + LLM post-correction" to automatically generate **interlinear glossing**, serving language-documentation fieldwork. **The shared bottleneck of both is "not enough people"**—materials must be written by teachers, annotations made by linguists. The evidence this paper provides is that, on *judgment*-type tasks (this is Zhuang, this is Chinese, these two correspond, this one has an error), LLMs can replace human judgment, and the **scale can reach 4,455 documents / 25.02 million characters at a data-construction API cost of about ¥300**.

For endangered and minority languages, this conclusion has direct operational meaning: **a community without linguists may still independently build usable language technology.**

### 1.4.2 For data engineering: the judgment layer can be automated, the decision layer cannot

In 2026, agentic data engineering has been formalized (arXiv:2605.30407 defines it as a closed loop in which LLM agents autonomously curate training data, specialized to a fixed student model; the teacher model is likewise fixed). But existing instances all live in controlled environments—tasks built for the occasion, deterministic evaluators, clean inputs.

What this paper offers is a real-world instance, and the **least friendly kind**: the data sources are real web documents containing typos, footnotes, serial splits, and bilingual interleaving; the task definition is vague (what counts as "mutual translation"); the evaluator is an external benchmark that cannot be edited by us.

Under such conditions the pipeline still ran through—**and it did so not by being "fully automatic" but along a clean boundary: the judgment layer (what class does this belong to) can be automated and verified against independent criteria, whereas all 14 items of the decision layer (what to train, when to overturn and rebuild after a blind spot was found) were made by humans, and 2 of them were precisely cases where humans saw problems the AI pipeline could not see (items 2 and 8 of the §3.2 inventory).** This supplies sharpened empirical data for the judgment that "data engineering must keep humans in the loop": what needs humans is not every link, but decisions and blind-spot identification. This distinction is expanded in the discussion chapter (5.1).

### 1.4.3 For agent applications: a reusable "judge, don't generate" pattern

The dominant form of current agent applications is "generation"—writing code, copy, reports. The shared risk of these applications is that **model errors enter the final product directly and are hard to trace**.

The "judge, don't generate" pattern of this paper offers another possibility: place the agent in the position of a **classifier / verifier / matcher**, whose output is structured, programmatically checkable labels ("the role of this segment is z", "these two are pair no. 3", "this item fails QC, the reason is omission"), rather than free text. Doing so has three benefits:

1. **Cost is lower by about two orders of magnitude.** Output tokens drop from "a whole translation" to "a label"; measured output volume drops by ~100×.
2. **Errors are locatable.** A wrong label can be checked by writing a program (e.g., "a Zhuang passage classified as Chinese" is directly detectable by CJK ratio); a wrong generation can only be found by human reading.
3. **It cannot pollute downstream stages.** Because it is judgment rather than generation, judgment results never enter training targets in invisible ways.

This pattern is not limited to language data—it applies to any scenario requiring large-scale human classification/pairing/QC, e.g., triage in medical-imaging annotation, clause alignment in legal documents, page stitching in classical-text digitization.

### 1.4.4 For society: a replicable sample of digital language equity

The coverage gap of language AI is not a technical inevitability but a consequence of data distribution. Multiple 2026 works have already characterized the matter as "epistemic injustice" and "structural inequality" (Khanna et al., 2025; KIEP, 2026). But after the characterization, what is missing is a **deployable solution**—especially for language communities without funding or annotation teams.

The solution this paper offers is characterized by **low cost and low barriers**: no GPU cluster is required (the final model is 9B + QLoRA, runnable on a single 24G card); the judgment layer of data construction requires no item-level native-speaker annotation (assessment of model translation quality still requires native speakers, in progress under the Ref-Anchor-MQM protocol, see §5.5.6); no corpora need to be purchased (public web text is used); total cost is about ¥800 (roughly ¥300 of API calls for data construction plus ¥500 of rented GPU time). **This means it is affordable for resource-constrained communities**, rather than yet another result only large labs can reproduce.

At the same time the ethical boundary must be written clearly: this paper's data comes from public web text, and community consent was not sought (see 2.4.2). The "data sovereignty" position advanced by MTOB (Tanzer et al., ICLR 2024)—communities should retain control over their own language data—is a criterion this paper does not yet satisfy. We present it as a limitation, not a virtue.

---

## 1.4.5 Data and materials availability

The data of this paper consists of two parts:

- **Project-built corpora**: structured data (aligned pairs, constrained translation, writing/continuation, augmented samples) constructed by the automated pipeline on public text; these are the property of this work and can be released with the paper
- **Public text material**: publicly accessible web text; copyright belongs to the original rightsholders, and this paper **does not redistribute the originals or reconstructible fragments**, reporting only scale and statistics

The paper and the open-source package provide:

- **Statistics and distributions** of the cleaned and constructed data (document counts, character counts, class composition, contamination hits)
- Pipeline **code** and **configuration** (without the corpora themselves)
- The public evaluation benchmark used (ZhuangBench, released by a third party)
- Model adapter weights and inference scripts

It is also stated explicitly: this paper collected no non-public data of any individual or community; all materials used are publicly accessible text, or were constructed thereon by this project's automated pipeline. This is the other side of the ethical boundary described in 1.4.4, and is also an explicit limitation of this paper.

## 1.5 Organization

- **Chapter 2** surveys four lines of related work: machine translation for extremely low-resource languages, data engineering for low-resource languages, evaluation methods and traps, and data sovereignty and community participation, and states this work's position on each line.
- **Chapter 3** details the data engineering: the complete human-guided, judgment-layer-automated chain from 11 years of raw corpora to 149,224 training items, reporting all 14 human interventions truthfully item by item.
- **Chapter 4** reports training and experiments: configuration and results of the 11 incremental rounds, the ZhuangBench main table, statistical tests, and the 7 failed experiments.
- **Chapter 5** discusses: why separating judgment from generation preserves data lineage, why aggregate metrics mask category-level failures, this work's place in the RSI debate, and ten limitations (the two most in need of follow-up being a **same-budget controlled comparison** and the **ongoing native-speaker human evaluation**).

---

## References of this chapter

> The full bibliography is in `论文_References_EN.md` (a unified table for the whole paper).

1. Zhang, C., Liu, X., Lin, J., & Feng, Y. (2024). *Teaching Large Language Models an Unseen Language on the Fly*. Findings of ACL 2024, 8783–8800. DOI: 10.18653/v1/2024.findings-acl.519
2. Khanna, S., et al. (2025). *Invisible Languages of the LLM Universe*. arXiv:2510.11557. (Four categories: Strongholds 33% / Digital Echoes 6% / Fading Voices 36% / Invisible Giants 27%)
3. Korea Institute for International Economic Policy (KIEP) (2026-07). *AI divide trends and implications arising from imbalance in language data*. (About 400 of the world's 7,000+ languages have usable digital data)
4. Microsoft (2026-04). *Urges AI language inclusion as English-heavy systems drive uneven global adoption*. (Fewer than 100 languages have enough digital presence to influence AI)
5. *Is Recursive Self-Improvement Really Here?* Communications of the ACM, 2026-11 (online 2026-10-15). https://cacm.acm.org/news/is-recursive-self-improvement-really-here/
6. *Exploring Autonomous Agentic Data Engineering for Model Specialization*. arXiv:2605.30407 (2026-05).
7. Tanzer, G., et al. (2024). *A Benchmark for Learning to Translate a New Language from One Grammar Book* (MTOB). ICLR 2024.
8. Christian, S. (2026). *Creating Grammar Teaching Material for Endangered Languages with Hybrid Grammar Induction* (HYGRAM). Findings of ACL 2026, 26628–26643. DOI: 10.18653/v1/2026.findings-acl.1327
9. *Hybrid Neural-LLM Pipeline for Morphological Glossing in Endangered Language Documentation: A Case Study of Jungar Tuvan*. Field Matters 2026. https://aclanthology.org/2026.fieldmatters-1.3/
10. *Indigenous Writing Systems Matter: Rethinking NLP beyond Alphabetic Bias through Script-Aware Modeling*. ComputEL-9, 2026. https://aclanthology.org/2026.computel-1.13/
11. Vamvas, J., et al. (2026). *Translation Asymmetry in LLMs as a Data Augmentation Factor: A Case Study for 6 Romansh Language Varieties*. Findings of EMNLP 2026, 4837–4861.
12. State Council of the People's Republic of China. *Zhuang Orthography Scheme* (adopted at the 63rd executive meeting, 1957-11-29). Written Zhuang is one of the four minority scripts printed on Renminbi banknotes.
13. Survey work on Zhuang language information processing (Chinese Information Processing Society of China; paraphrased without naming specific institutions): Chinese–Zhuang neural machine translation and speech translation systems were launched by industry and sectoral institutions in 2017–2018; corpora come mainly from official document translations, small and sparse; Zhuang has 13 dialect areas with Wuming as the standard pronunciation.
14. Cheng, S., et al. (2025). *Seed-X: Building Strong Multilingual Translation LLM with 7B Parameters*. arXiv:2507.13618. (7B, 28 languages, CoT instruction tuning + RL; cited in §1.2 as the contrast case of the "high-quality data + small parameters" line.)
