# Chapter 1 Introduction

> Status: draft (2026-10-28). All evaluation figures in this chapter can be reproduced with the recomputation commands in Appendix B.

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

- **Small and sparse corpora.** The new Zhuang orthography was only promoted from 1982; the available text consists mainly of translations of government documents, with limited scale and a single domain.
- **Large dialect divergence.** Zhuang comprises 13 dialect areas, with the standard pronunciation based on the Wuming variety; covering standard Zhuang alone cannot address actual usage scenarios.
- **No mature toolchain.** Tokenisation, part-of-speech tagging, and syntactic parsing—infrastructure that comes "for free" in high-resource languages—must be built from scratch for Zhuang.

By 2026, general-purpose large models can indeed "speak a little" Zhuang, but a clear gap to usability remains. Our measurements on the same benchmark illustrate this "usable but not yet stable" state: with naive prompting, DeepSeek-v4-flash reaches 10.82 BLEU / 35.66 chrF on Chinese→Zhuang, an order-of-magnitude improvement over GPT-4's zero-shot result, but **22 of 200 outputs were truncated and 20 contained non-target-language material** (digits, English, or Chinese mixed in). In other words, the model can emit Zhuang words, but it cannot yet reliably "write a passage of Zhuang".

This is the starting point of this work: **a language with 1,800万 (18 million) speakers lacks not speakers but data; and the reason data are lacking is not that nobody is willing to produce them, but that "producing data" is itself extremely difficult.**

### 1.1.2 Why it is "hard": two of three preconditions are missing

Machine translation for low-resource languages currently follows three mainstream routes, each with a hard precondition (see Chapter 2 for details):

| Route | Typical practice | Precondition |
|---|---|---|
| Continued pre-training + fine-tuning | Continue pre-training on monolingual corpora, then SFT on a small parallel corpus | Requires **monolingual** corpora of some scale |
| Data synthesis (back-translation / distillation) | Translate monolingual corpora with a strong model to create pseudo-parallel data | Requires a **sufficiently strong teacher model** |
| Prompt-based in-context learning | Insert dictionaries, example sentences, and grammar rules into the prompt | Requires a **usable linguistic resource package** |

For Zhuang, the situation is this: monolingual corpora have accumulated to some extent (publicly accessible web text together with project-constructed corpora), but **the teacher model is weak** (general models fail almost completely in the zero-shot setting, and data generated with them would teach the student their errors along with everything else), and **the linguistic resource package is incomplete** (there is no public syntactically annotated treebank, and the dictionaries, while publicly available, lack a structured electronic format).

Only one route therefore remains: **construct the training data ourselves from the raw corpus.** That is, data engineering.

And this is precisely the step widely regarded as the hardest to automate. In a 2026 discussion of recursive self-improvement (RSI), Solar-Lezama of MIT judged that most of today's work on improving models is data collection—paying people to produce and judge training outputs, or building pipelines that generate data automatically—**and that such tasks resist automation precisely because they require humans to identify the blind spots and limitations of existing models** (*Is Recursive Self-Improvement Really Here?*, CACM, 2026-07).

A language with no native-speaker annotation team and no ready-made pipeline must build its own data; and industry consensus holds that building data requires a human in the loop. **This work operates on exactly this contradiction.**

---

## 1.2 Approach: let AI judge, not generate

We made a deliberate choice: **use large models for every key judgement in data construction, but refuse to use them wherever content must be produced.**

Concretely, the models are asked to answer questions such as:

- Is the body of this article Zhuang, Chinese, or alternating Zhuang–Chinese? (classification)
- Are these two paragraphs translations of each other? (alignment)
- Does this translation contain omissions, misalignment, or grammatical errors? (quality control)
- After normalising this title, is it another instalment of the same serial? (aggregation)

What the models are **not permitted** to do is translate Zhuang into Chinese and then treat that translation as a training target.

> **Caveat—a point that must be stated precisely**: The teacher model did participate in the generation of **source sentences**—among the 15,441 Chinese→Zhuang samples in `distill_trans_ZY2ZW`, the Chinese source sentences were generated by DeepSeek and the Zhuang answers are human originals. But **the training targets (answers) are still human text**.
> The accurate formulation is therefore "the teacher contributes no training target", not "the teacher contributes not a single word". The effect of this 10.3% of the data on the results
> **has not been examined by a proportion ablation** (see 5.5.3).

This distinction is not pedantic; it has testable consequences. If the training targets were generated by the teacher model, the capability ceiling of a 9B student would be locked by the teacher—no amount of training could surpass it. In our core translation data, by contrast, all answers come from human-written public texts: official bilingual materials and publicly published Zhuang–Chinese dictionaries. **The teacher model contributes only the judgement "whether these two passages are a pair", not a single word of translation.**

Under this principle we built a complete pipeline:

```
4,455 raw articles (2,502万字 / 25.02 million characters)
  ↓ LLM classification (emits only a category label, not the body text)
Pure Zhuang 3,411 / Zhuang–Chinese parallel articles 656 / Pure Chinese 388
  ↓ title-anchor aggregation + semantic alignment (6 iterations) + quality control (1,199 mismatches removed)
  ↓ pure-code construction (seven construction scripts, writing 4 task directories) + controlled distillation supplementation
149,224 training instances (+114 augmented = 149,338)
  ↓ Qwen3.5-9B + QLoRA (v1→v11, 11 incremental continued-training rounds)
v10 (adopted as final)
  ↓ ZhuangBench external benchmark (164 clean items)
Chinese→Zhuang chrF 60.17 / BLEU 28.95; Zhuang→Chinese chrF 40.03 / BLEU 46.06
```

**Measured results of this work**:

- **Chinese→Zhuang**: v10 achieves chrF **60.17**, ahead of the strongest API baseline GLM (40.65) by **19.19 points** (mean difference in paired sentence-level chrF, 95% CI [17.07, 21.41], p<0.001), and ahead of DeepSeek (35.66) by 24.22 points; BLEU is 28.95, 2.7 times DeepSeek's 10.82. The lead is significant at all three difficulty levels (see the empirical bootstrap in 4.3.1).
- **Zhuang→Chinese**: **no significant difference was detected** relative to DeepSeek (40.03 vs 40.50) or GLM (40.45) (p=0.886 / 0.597, minimum detectable effect (MDE) 3.76–4.21 chrF). It must be stated that "no difference was detected" does not mean "equivalent"; at this sample size, differences below 3.8 points cannot be detected.
- **Numerical comparison with published results**: on ZhuangBench, the highest figures reported in the original paper's Table 1 are 16.4 BLEU (Chinese→Zhuang) and 31.9 BLEU (Zhuang→Chinese). This work reaches 32.20 and 47.06 on the full 200 items, and 28.95 and 46.06 on the **stricter 164-item** subset. In our search (ACL Anthology + arXiv cs.CL, as of 2026-10) we found no other public work reporting absolute scores on this benchmark. Comparison boundaries are given in 4.6.3.
- **Degree of human involvement**: the full pipeline comprises **205 scripts / 26,945 lines** (excluding snapshot backups and figure scripts; 134 / 17,331 in the root directory), of which 39 scripts in the root directory call LLM APIs directly. Humans made **three key decisions** (choice of base model, organisation of the data, and number of training rounds; plus several sampling checks and decisions on data-source inclusion), and **annotated not a single instance**.

This pipeline also left behind **7 failed experiments** (self-generated back-translation, monolingual continued pre-training, lexical injection, retrieval augmentation and reranking, antonym substitution, mechanical paragraph pairing, and training-format drift), each with recomputable numbers and an identified root cause. In the field of low-resource languages, **records of failure are scarcer than records of success**, and we treat them as an output of equal importance.

---

## 1.3 Main contributions

**C1 | A complete automated data-engineering instance for a language that is an "Invisible Giant".**
For an extremely low-resource language with no native-speaker annotation team, no off-the-shelf NLP toolchain, and no strong teacher model, we built 149,224 training instances from multi-source public corpora (4,455 articles / 2,502万字 / 25.02 million characters), with the entire pipeline reproducible (205 scripts / 26,945 lines). This is a long-horizon instance of "agentic data engineering" (arXiv:2605.30407)—a paradigm formalised in 2026—on **a real language, real dirty data, and a public external benchmark**.

> **Caveat**: As of 2026-10, our search (ACL Anthology + arXiv cs.CL) found no comparable instance at this scale; however, we searched only English-language literature and major conferences, so similar work in other language communities cannot be excluded. Claims of the "first" kind should be re-verified by search before the final version.

**C2 | The "judgement-only, non-generative" principle and its verifiable consequences.**
**100%** of the answers in the core translation data come from human public text (human-written answers account for **79.3%**, 118,342/149,224); the models only make judgements and produce no translations. The consequence is testable: if the training targets were model-generated, a 9B student could not surpass the teacher on an external benchmark; yet this work exceeds DeepSeek by 24.22 chrF on Chinese→Zhuang. **This turns "data provenance" from a slogan into a claim that numbers can refute.**

**C3 | A reusable evaluation methodology and a complete list of failures.**
We report three of the six pitfalls in evaluation and give corrections: deleting whitespace during normalisation distorts BLEU; the decontamination criterion is changed from one-sided to two-sided (36 → 65 hits, and 164 → 135 items in the sensitivity check); and **whether the main table uses sentence-level or corpus-level chrF can flip the sign of the difference** (same comparison: sentence-level mean +0.19, corpus-level −0.47). We also release 7 failed experiments with identified root causes. Such "negative results plus methodological correction" are rare in the literature, yet they are worth more to successors than yet another positive result.

> **Caveat (C3 addendum)**: Among the three pitfalls reported here, "one-sided vs. two-sided decontamination criteria" and "sentence-level vs. corpus-level chrF" are **newly identified and directly reusable** methodological problems; "whitespace deletion during normalisation" is a new instance of a known problem. Readers citing this work should distinguish them accordingly.

**C4 | Computational observations about the Zhuang language itself (observational contribution, see §5.7)**
On real corpus data we record three phenomena that have rarely been quantified but bear directly on cross-lingual processing: ① **polysemy of proper names**—the form `Vugungh` refers to 4 different entities across 7 corpus articles (the Wukong spacecraft / Wu Gong / Yu Gong / Sun Wukong), because wu-kong / wu-gong / yu-gong converge on the same written form in Zhuang orthography; ② **inconsistent word segmentation and concatenation**—the same proper name is sometimes written `Vugungh` and sometimes merged into `Vugunghyawjraen`, so literal matching fails; ③ **typological contrast**—noun phrases are head-initial with postnominal modifiers, the reverse of Chinese; classifiers are obligatory; and Chinese loanwords fall into an old and a new stratum (old loans are fully Zhuangised, new loans retain Chinese phonology). These three observations offer a **possible mechanistic explanation** for why "dictionary lookup plus word-by-word substitution yields limited gains in Zhuang"—the three-arm experiment in Chapter 4 provides indirect support: terminology injection made both v6 and DeepSeek worse (−1.80 / −1.10), indicating that the bottleneck is not lexical. But this is only indirect evidence, and the three linguistic phenomena themselves have not been tested in dedicated experiments. It should be noted that the experiment tested "vocabulary injection is ineffective", **not** the three linguistic phenomena directly; their quantitative validation still requires dedicated experiments (see §5.7).

---

## 1.4 Significance

The value of this work is not confined to Zhuang–Chinese translation. It has spillover effects at four levels.

### 1.4.1 For linguistics: from "studying language" to "building infrastructure for a language"

Traditional linguistic research produces descriptions (grammars, dictionaries, corpora), and those descriptions serve humans. This work presents a feasibility case for another path: **turning linguistic research into executable decision rules so that machines take over data curation, and thereby freeing linguists from instance-by-instance proofreading.**

Concretely, the linguistic knowledge used here includes: the orthography and word-segmentation conventions of the new Zhuang script (Zhuang teaching material from public text); the bidirectional entries of Zhuang–Chinese dictionaries (23,968 / 52,383 entries); official terminology from government announcements (2,655 terms); and 292 annotated grammar rules (126 from teaching slides + 166 from published papers). These are "dead" linguistic descriptions; this work turns them into "live" pipeline components—language-identification criteria, alignment signals, and terminology constraints.

This line of thinking shares its origin with a new 2026 direction but takes the opposite path. HYGRAM (Christian, 2026) in Findings of ACL 2026 uses typological priors, Bayesian inference, and LLM generation to produce **grammar teaching materials**, serving classroom instruction in endangered languages; the Field Matters 2026 work uses "neural sequence labelling + LLM post-correction" to generate **interlinear glossing** automatically, serving language-documentation fieldwork. **The shared bottleneck of both works is "not enough people"**—textbooks must be compiled by teachers, and glosses must be produced by linguists. The evidence this work provides is that for "judgement"-type tasks (this is Zhuang, this is Chinese, these two paragraphs correspond, this item is erroneous), LLMs can replace human judgement, and **the scale can reach 4,455 articles / 2,502万字 / 25.02 million characters at a cost of only a few US dollars**.

For endangered and minority languages, this conclusion has direct operational implications: **a community without linguists may still be able to build usable language technology on its own.**

### 1.4.2 For data engineering: showing that "the hardest step to automate" can indeed be automated

In 2026, agentic data engineering has been formalised (arXiv:2605.30407 defines it as a closed loop: an LLM agent autonomously curates training data to specialise a fixed student model; the teacher model is also fixed). But the existing instances all sit in controlled environments—purpose-built tasks, fixed evaluators, clean inputs.

What this work offers is a real-world instance, and of **the least friendly kind**: the data sources are real-world web text containing typos, footnotes, instalments split across documents, and mixed bilingual layouts; the task is vaguely defined (what counts as "being translations of each other"); and the evaluator is an external benchmark that cannot be modified.

Under such conditions the pipeline still ran through. **This constitutes an empirical counterexample to the judgement that "data engineering must have a human in the loop"**—note, an *empirical counterexample*, not a *refutation*. What we automated is the judgement layer (what category this passage belongs to), not the decision layer (what to train on, and why to organise the data this way). Humans remain the architects; AI is the skilled worker. This distinction is developed in the discussion chapter (5.1).

### 1.4.3 For agent applications: a reusable "judge, do not generate" pattern

The dominant form of agent applications today is "generation"—writing code, copy, and reports. The shared risk of such applications is that **model errors enter the final artefact directly and are hard to trace.**

The "judgement-only, non-generative" pattern here offers an alternative: place the agent in the role of **classifier / verifier / matcher**, emitting structured labels that a program can check ("the role of this paragraph is z", "these two paragraphs are pair 3", "this item fails quality control, the reason being an omission") rather than free text. This has three benefits:

1. **Roughly two orders of magnitude cheaper.** Output tokens drop from "a full translation" to "a single label"; the measured output volume falls by about 100×.
2. **Errors are locatable.** A wrong label can be checked programmatically (for example, "a Zhuang paragraph labelled Chinese" can be caught directly by its CJK ratio); a wrong generation can only be caught by a human reader.
3. **No downstream contamination.** Because the output is a judgement rather than a generation, judgements do not enter training targets in an "invisible" way.

This pattern is not limited to language data—it applies to any setting that requires large amounts of human classification, pairing, or quality control, such as triage in medical image annotation, clause alignment in legal documents, and page reassembly in the collation of historical texts.

### 1.4.4 For society: a replicable example of digital language equity

The coverage gap in language AI is not a technical necessity but a consequence of data distribution. Several 2026 works have characterised this as "epistemic injustice" and "structural inequality" (Khanna et al., 2025; KIEP, 2026). But characterisation has been followed by a shortage of **actionable solutions**—especially for language communities that have neither funding nor annotation teams.

The key features of the approach offered here are **low cost and low barriers to entry**: no GPU cluster is required (the final model is 9B + QLoRA, runnable on a single 24 GB card), no native-speaker team is required (the judgements are made by AI), no corpus purchase is required (publicly accessible text is used), and the total API cost is on the order of a few tens of RMB. **This means it is affordable for resource-constrained communities**, rather than yet another result that only large companies can reproduce.

At the same time, the ethical boundaries must be stated explicitly: the data here come from publicly accessible text and project-constructed corpora, and no community consent was solicited (see 2.4.2). The "data sovereignty" position advanced by MTOB (Tanzer et al., ICLR 2024)—that communities should retain control over data in their own language—is one criterion this work does not yet meet ethically. We present it as a limitation rather than a virtue.

---

## 1.4.5 Data and material availability

The data used here consist of two parts:

- **Project-constructed corpora**: structured data (aligned sentence pairs, constrained-translation instances, writing/continuation samples, augmented items) generated by the automated pipeline over public text. This part is our own and is released with the paper.
- **Public text materials**: taken from publicly accessible web text, public government documents, and publicly published dictionaries; copyright remains with the original rights holders. This work does **not** redistribute the source text or any reducible excerpt of it, and reports only scale and statistics.

This work and the accompanying open-source package provide:

- **statistics and distributions** after cleaning and construction (number of articles, character counts, category composition, contamination detection counts)
- the pipeline **code** and **configuration** (excluding the corpus itself)
- the public benchmark used for evaluation (ZhuangBench, released publicly by a third party)
- model adapter weights and inference scripts

It should also be stated explicitly that this work has collected no non-public personal or community data; all materials are either publicly accessible text or constructed over it by this project's automated pipeline. This is the other side of the ethical boundary described in 1.4.4 and an explicit limitation of this work.

## 1.5 Organisation of the thesis

- **Chapter 2** reviews four lines of related work—machine translation for extremely low-resource languages, data engineering for low-resource languages, evaluation methods and pitfalls, and data sovereignty and community participation—and states where this work sits on each line.
- **Chapter 3** details the data engineering: the full pipeline from 11 years of raw corpus to 149,224 training instances, explaining step by step "which judgements AI makes and which it does not".
- **Chapter 4** reports training and experiments: the configuration and results of 11 incremental continued-training rounds, the ZhuangBench main table, statistical tests, and the 7 failed experiments.
- **Chapter 5** discusses why "judgement-only, non-generative" preserves data provenance, why aggregate metrics mask failures in key categories, where this work sits in the RSI discussion, and ten limitations (of which the two most in need of remediation are a **controlled comparison on the same base model** and an **ongoing human evaluation by native speakers**).

---

## References cited in this chapter

> Full bibliography in `论文_参考文献.md` (unified table for the whole book).

1. Zhang, C., Liu, X., Lin, J., & Feng, Y. (2024). *Teaching Large Language Models an Unseen Language on the Fly*. Findings of ACL 2024, 8783–8800. DOI: 10.18653/v1/2024.findings-acl.519
2. Khanna, S., et al. (2025). *Invisible Languages of the LLM Universe*. arXiv:2510.11557. (Four-way classification: Strongholds 33% / Digital Echoes 6% / Fading Voices 36% / Invisible Giants 27%)
3. Korea Institute for International Economic Policy (KIEP) (2026-07). *Trends and Implications of the AI Divide Arising from Language Data Imbalance* [언어 데이터 불균형에 따른 AI 디바이드 동향과 시사점]. (Of 7,000+ languages, about 400 have usable digital data.)
4. Microsoft (2026-04). *Urges AI language inclusion as English-heavy systems drive uneven global adoption*. (Fewer than 100 languages have enough digital presence to influence AI.)
5. *Is Recursive Self-Improvement Really Here?* Communications of the ACM, 2026-07. https://cacm.acm.org/news/is-recursive-self-improvement-really-here/
6. *Exploring Autonomous Agentic Data Engineering for Model Specialization*. arXiv:2605.30407 (2026-05).
7. Tanzer, G., et al. (2024). *A Benchmark for Learning to Translate a New Language from One Grammar Book* (MTOB). ICLR 2024.
8. Christian, S. (2026). *Creating Grammar Teaching Material for Endangered Languages with Hybrid Grammar Induction* (HYGRAM). Findings of ACL 2026, 26628–26643. DOI: 10.18653/v1/2026.findings-acl.1327
9. *Hybrid Neural-LLM Pipeline for Morphological Glossing in Endangered Language Documentation: A Case Study of Jungar Tuvan*. Field Matters 2026. https://aclanthology.org/2026.fieldmatters-1.3/
10. *Indigenous Writing Systems Matter: Rethinking NLP beyond Alphabetic Bias through Script-Aware Modeling*. ComputEL-9, 2026. https://aclanthology.org/2026.computel-1.13/
11. Vamvas, J., et al. (2026). *Translation Asymmetry in LLMs as a Data Augmentation Factor: A Case Study for 6 Romansh Language Varieties*. Findings of EMNLP 2026, 4837–4861.
12. State Council, *Zhuang Orthography Scheme* (adopted at the 63rd meeting of the State Council, 1957-11-29). Written Zhuang is one of the four minority scripts printed on Renminbi banknotes.
13. Chinese Information Processing Society of China (CIPS), survey on Zhuang information processing (paraphrased; specific institutions not named): between 2017 and 2018, industry and sectoral institutions successively launched Chinese–Zhuang machine translation and speech translation systems; the corpora derive mainly from translations of official documents and are small and sparse; Zhuang comprises 13 dialect areas, with the standard pronunciation based on the Wuming variety.
