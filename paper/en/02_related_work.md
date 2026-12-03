# Chapter 2 Related Work

> Only four lines directly relevant to this work are covered; for each we state "what they achieved, what they left open, and which part we take up".

---

## 2.1 Machine translation for extremely low-resource languages

### 2.1.1 Problem definition and mainstream routes

Extremely low-resource (XLR) languages typically refers to languages with parallel corpora on the order of a few thousand sentences. There are three mainstream routes:

| Route | Representative practice | Precondition |
|---|---|---|
| **Continued pre-training + fine-tuning** | Continue pre-training on monolingual corpora, then SFT on a small parallel corpus | Requires monolingual corpora of some scale |
| **Data synthesis (back-translation / distillation)** | Translate monolingual corpora with a strong model to create pseudo-parallel data | **Requires a sufficiently strong teacher model** |
| **Prompt-based in-context learning (ICL)** | Insert dictionaries, example sentences, and grammar rules into the prompt | Requires a usable linguistic resource |

**The language addressed by this work lacks two of the three preconditions simultaneously**: there is no usable teacher model (general large models are close to failing in the zero-shot setting on this language), and there is no ready-made linguistic resource package. The only asset is bilingual aligned material in publicly accessible web text.

### 2.1.2 ZhuangBench and DiPMT++ (ACL 2024 Findings)

Zhang et al. (2024) is the direct predecessor of Zhuang NLP. They did three things:

1. **Built ZhuangBench**: a Zhuang–Chinese dictionary (16,031 words, collected from an online dictionary site) + a parallel corpus (4,944 pairs, from government work reports, textbooks, and dictionary example sentences) + a test set (200 sentences, split into easy/medium/hard).
2. **Proposed DiPMT++**: a training-free ICL framework whose two key designs are **dictionary coverage completion** (Giza++ bilingual lexicon induction + synonym expansion) and **retrieval of similar example sentences**.
3. **User study**: recruited participants with no knowledge of Zhuang and reported a positive gain from the framework in assisting human translation.

**What they left open**:

- The paper does not report any decontamination between the test set and the training data; when reproducing their work, we found overlap between the easy split and some textbook sources, and therefore performed decontamination ourselves (see 3.6).
- The training-free method scores poorly on the hard split (GPT-4 Chinese→Zhuang hard-split BLEU 7.4), and the authors themselves concede that it "may not yet be sufficient for practical use".
- No parameter fine-tuning was performed; only a single Llama-2-7B fine-tuned baseline appears in Table 1 (Chinese→Zhuang 6.5), on which basis they conclude that "training-free methods approach or even exceed fine-tuning of small models".

**This work takes up the third point**: using the same benchmark and the same dictionary source, but following the fine-tuning route end to end, to examine "where the ceiling of fine-tuning actually lies".

### 2.1.3 Translation asymmetry (EMNLP 2026 Findings)

Vamvas et al. (2026) identify an important regularity across 6 Romansh varieties: **LLMs tend to confuse varieties when translating into a low-resource language, but perform well when translating out of it**. Synthetic data should therefore be generated in the "into the high-resource language" direction—only this direction surpasses the Gemini 3 Pro baseline (+23 BLEU for the lowest-resource variety).

**Relevance to this work**: in the prototyping stage we independently adopted the same direction (using a unidirectional Zhuang→Chinese model to generate Chinese drafts), on the grounds that "the pre-training corpus is predominantly Chinese, so a model given Zhuang input will output according to Chinese grammar". That was an empirical judgement; it now has literature support. This work is an independent confirmation of this regularity.

### 2.1.4 Curriculum-style fine-tuning (LoResLM 2026)

Umar et al. (2026) perform two-stage QLoRA on Nupe–English: first training on 34k noisy parallel sentences, then continuing on 12k cleaned sentence pairs, raising chrF++ from 22.73 to 41.10 and substantially surpassing NLLB-200.

**Relevance to this work**: this belongs to the same family of ideas as the "vocabulary → short sentences → medium sentences → long sentences" curriculum rearrangement in this project's prototype—**data order is itself a variable**. They validated "noisy → clean" with a controlled experiment; the "short → long" order in this project **is a prototyping-stage practice that was neither adopted nor examined in the present phase** (the level sequence in v10 was measured to be random, with 739 inversions out of 2,095). It is therefore a **hypothesis awaiting examination**, not a conclusion validated by this work.

---

## 2.2 Data engineering for low-resource languages

### 2.2.1 Agentic data engineering

A paper from May 2026 (arXiv 2605.30407) formalises this paradigm:

> An end-to-end closed loop—an LLM agent autonomously curates training data to specialise a fixed student model; the teacher model is also fixed.

Formal objective: the agent searches for a data-processing policy `P_A` that maximises `Eval(SFT(student model, P_A(task, teacher model)))`.

**Relation to this work**: structurally isomorphic—fixed student model (9B), fixed teacher model (API model), an agent responsible for data curation, and evaluation scores as feedback.

**Difference**: theirs is a **controlled experimental environment** (purpose-built tasks, fixed evaluators); ours is **a real language, a real corpus, and a public external benchmark**.

**This positioning is the methodological footing of this work**: not to propose a new paradigm, but to provide a complete instance of that paradigm on a real extremely low-resource language, including the engineering effort and a list of failures.

### 2.2.2 Large-scale synthetic data (ACL 2026)

Chitale et al. (2026) present UPDESH, which uses open-source large models (≥235B) over Wikipedia content in each language to synthesise 950万 (9.5 million) instruction instances bottom-up, covering 13 Indic languages. They conclude that "culturally grounded data-curation strategies outperform purely translation-based approaches", and that the gains are most pronounced for mid- and low-resource languages.

**Relevance to this work**:

- **Scale comparison**: 950万 (9.5 million) vs. our 14.9万 (149,000), about 64× smaller (close to two orders of magnitude). **This is a reminder that we cannot use "more data" as a selling point**; only "degree of automation" and "data provenance" can serve that role.
- **Methodological comparison**: they rely on large-model generation; we rely on human-produced target text plus AI judgement. The trade-offs between the two routes should be discussed in the discussion chapter.

### 2.2.3 Multi-agent language data cleaning (2026)

OSASERI & Usiobaifo (2026) propose a multi-agent framework for Nigerian languages (Yoruba, Hausa, Igbo, Nigerian Pidgin) that automates the full pipeline from web discovery and language identification through cleaning and structuring to annotation, reporting 93% precision and 92% recall for language identification (*A Multi-Agent LLM Framework for Nigerian Language Data Engineering*, JETE 8(3), 19–33).

**Relevance to this work**: of the related work surveyed, this is the closest to ours. **Our gap is that we report no precision/recall**—we report only agreement with another rule-based criterion (75.7%, with 96.6% recall on the parallel class). To benchmark against such work, a portion of the data must be annotated by humans as a gold standard.

### 2.2.4 Weakly supervised data construction (LREC 2026)

An LREC 2026 paper (Panahi et al., 2026, *SynthLLM*) uses a generate-and-annotate paradigm—a smaller model generates text and a stronger model annotates it—to build 100,000 synthetic Farsi NLI instances. It shares with this work the idea of supplementing low-resource tasks with synthetic data, but its task is classification rather than translation, and it does not use Wikipedia internal links.

**Common ground with this work**: **using structural signals in place of human annotation**. They use hyperlinks; we use bilingual layout structure (Zhuang title + Chinese title + Zhuang body).

### 2.2.5 The small-parameter, data-centric route: Seed-X (2025)

Seed-X (Cheng et al., arXiv:2507.13618) attains translation quality comparable to GPT-4o and Gemini-2.5 across 28 languages with 7B parameters, via large-scale high-quality multilingual pretraining + CoT instruction tuning + reinforcement learning (PPO with a reward model). It is a representative piece of evidence for the judgment that "high-quality data can let small parameter counts match large models".

**Contrast with this work**: all 28 languages of Seed-X are resource-rich; its key assets are data scale, quality pipelines, and compute. Zhuang has neither—its teacher model is itself unreliable (near-defunct zero-shot), and no large-scale multilingual pretraining corpus exists. This work therefore studies the situation Seed-X does not cover: **when the teacher is unavailable, linguistic knowledge fills the judgment gap, and agents take over the judgment steps of data engineering.** The two routes are complementary, not competing.

> **A counter-directional piece of evidence (recorded honestly)**: Alibaba's HalloMTBench multilingual translation hallucination benchmark (2025-10) reports that Seed-X-PPO-7B has the highest hallucination rate among 17 evaluated models—the reliability of the "small parameters match large models" route is being questioned by follow-up work; this work's design of anchoring training targets to human text is conservative with respect to this class of risk.

---

## 2.3 Evaluation methods and their pitfalls

### 2.3.1 Reliability of LLM-as-judge on extremely low-resource languages

Umar et al. (2026) find that LLM judges such as GEMBA and xCOMET correlate with human judgements at only **Kendall τ ≈ 0.21** on extremely low-resource languages, with inter-judge agreement of **Fleiss κ ≈ 0.27**—close to chance. The main cause is fluency bias.

Their remedy is **Ref-Anchor-MQM**: the judge is first forced to extract "key semantic units" from the human reference before scoring; after this change, agreement with humans rises to **τ = 0.71**.

**Relevance to this work**: **"cross-scoring by four models" cannot substitute for human evaluation**. If an LLM judge is to be used as a supplement, a reference-anchored protocol must be adopted—the human evaluation in this work is designed according to this protocol (§5.5.6).

### 2.3.2 Translationese bias

An ICML 2026 study (*Mitigating Translationese Bias in Multilingual LLM-as-a-Judge via Disentangled Information Bottleneck*) finds that LLM judges systematically prefer machine-translated text over human-written references, and that this bias is more pronounced in low-resource languages.

**Relevance to this work**: this suggests that designs such as "using an LLM to judge this work's translations against reference translations" require caution—**the judge itself may have a systematic preference for the reference**, and conclusions need corroboration from human evaluation.

### 2.3.3 Comparability of BLEU

BLEU is extremely sensitive to tokenisation and text normalisation. Two typical errors cause order-of-magnitude distortion:

1. **Deleting whitespace during normalisation**: once whitespace is deleted, a Chinese output collapses into a single token and BLEU approaches zero (measured here: an erroneous implementation yields 2.40, a correct one 46.06).
2. **Wrong tokeniser choice**: Chinese outputs must use `tokenize=zh`, and Latin-script languages such as Zhuang must use `tokenize=13a`; the wrong choice destroys word boundaries entirely.

**Before comparing BLEU across papers, one must confirm that tool, tokeniser, and normalisation all agree.** All scores in this work are produced uniformly by `scripts/eval_zhuangbench.py`; the evaluation settings are given in 4.2.3.

> For a systematic summary of the seven evaluation pitfalls, see §5.4 (this subsection lists only the two directly related to BLEU comparability).

---

### 2.3.4 Language technology in the service of language itself: a new direction in 2026

The preceding sections of this chapter concern "making machines translate better". A parallel research direction emerged in 2026: **using language models to serve linguistic work itself**—grammar teaching, language documentation, and writing-system modelling. Its relation to this work is not competition but a shared bottleneck.

##### 2.3.4.1 HYGRAM: automatic generation of grammar teaching materials (Findings of ACL 2026)

Christian (2026) proposes HYGRAM, which combines **typological priors, Bayesian inference, constrained LLM reasoning, and retrieval from sparse corpora and descriptive literature** to generate classroom teaching materials for specific grammar topics. It targets extremely low-resource settings: **a small corpus from about 10 hours of fieldwork plus any available reference materials** suffices to start. On 6 typologically diverse endangered languages, expert linguists evaluated content quality, pedagogical suitability, and cross-lesson consistency, concluding that it can produce coherent and usable course materials, with better quality when moderately explanatory evidence is available.

**Relevance to this work**: explicit grammar teaching is central to endangered-language revitalisation, but textbook development is highly labour-intensive and often falls on already overburdened teachers. HYGRAM addresses "where the teaching materials come from"; **this work addresses "where the data come from"**. Both share the same precondition: **a shortage of human hands**.

##### 2.3.4.2 Automatic interlinear glossing: the morpheme dictionary is a liability (Field Matters 2026)

The Jungar Tuvan work (Field Matters 2026) uses a two-stage pipeline of "neural sequence labelling + LLM post-correction" to generate interlinear glossed text (IGT) automatically, one of the most labour-intensive steps in language documentation. Three findings are noteworthy:

| Finding | Content |
|---|---|
| Retrieval augmentation helps | Prompts that retrieve relevant examples clearly outperform random example selection |
| **Morpheme dictionaries hurt** | In most cases, **providing a morpheme dictionary is worse than providing none** |
| Performance grows logarithmically with the number of examples | The gain from the number of few-shot examples is logarithmic, not linear |

**Relevance to this work (important)**: the second finding **independently reaches the same conclusion** as the term-injection experiment in Chapter 4—inserting dictionary entries into the prompt is not a gain but an interference (our measurement: v6 chrF 26.84→25.04, DeepSeek 29.38→28.28, both models declining). Together with Zhang et al.'s (2024) conclusion on Zhuang (bare word lists are ineffective, parallel example sentences are effective), **three independent lines of evidence point to the same thing: a bare word list is a bad signal; "how a whole sentence is translated" is a good signal.**

This three-way consistency means the negative results of this work are no longer isolated, and can be cited in the introduction as external corroboration.

##### 2.3.4.3 Writing-system bias (ComputEL-9, 2026)

*Indigenous Writing Systems Matter* (ComputEL-9, 2026) proposes a "script-aware" analytical framework, arguing that the structural bias of current NLP pipelines—designed mainly for alphabetic writing—systematically disadvantages indigenous and endangered languages that use other writing systems, and analyses the sources of bias in three stages: modelling, tokenisation, and evaluation.

**Relevance to this work**: Zhuang is written in a Latin-script orthography (the 1957 *Zhuang Orthography Scheme*); at the tokeniser level it appears to "have an advantage" (no UNK), but the cost is **non-standard word segmentation and concatenation conventions**—the same proper name is sometimes written `Vugungh` and sometimes merged into `Vugunghyawjraen`. We record this phenomenon and its effect on retrieval in Chapter 5 (§5.7.1–5.7.2). This shows that "alphabetic script" does not equal "tokeniser-friendly"; the **standardisation** of the writing system is the key variable.

##### 2.3.4.4 Overall growth of the low-resource direction (LoResLM 2026)

The second Workshop on Language Models for Low-Resource Languages (LoResLM 2026, co-located with EACL 2026) received **79 submissions and accepted 55**, covering **13 language families** and **11 research directions**. This scale corroborates that the direction is growing rapidly, and it also shows that competition is intensifying—"we worked on a low-resource language" is no longer enough on its own; **methodological contributions and negative results are where the differentiation lies**.

---

## 2.4 Data sovereignty and community participation

### 2.4.1 MTOB / Kalamang (ICLR 2024)

Tanzer et al. (2024) propose a benchmark for "learning to translate from one grammar book". Its accompanying social argument is **data sovereignty**—for small communities, having external organisations mix their language data into pre-training sets is inappropriate; a better path is for the community to retain control over its own data and to adapt a model using a small number of high-quality documents (a grammar book, a word list, a modest number of parallel sentences).

**Relevance to this work**: two things must be kept apart:

- **The data-construction stage does not require instance-level annotation by native speakers** (this is the methodological position): the corpus comes from publicly accessible web text and project-constructed data, no data were collected from the community, and judgement tasks are performed by agents with programmatic checks as a backstop.
- **Model-quality evaluation must be judged by native speakers** (this is a limitation, currently being addressed): automatic metrics cannot measure the appropriateness of proper names, culturally loaded words, or whether the register is idiomatic. Human evaluation for this project is under way (see §5.5.6).

Conflating the two leads to the erroneous conclusion that "we do not need human evaluation"—which is precisely the item this work most needs to add.

### 2.4.2 Ethical boundaries in comparison

| Dimension | Practice in this work |
|---|---|
| Corpus source | Publicly accessible web text (public news sites); no community data collected |
| Native-speaker involvement | None in the **data-construction stage** (methodological position); present in the **model-evaluation stage**, under way (§5.5.6) |
| Data release | Raw corpus not released; only methods and code made public |
| Model release | Embedding model / reranker releasable (no generative capability); translation model to be determined |

---

## 2.5 Summary: the position of this work

The intersection of the four lines is a gap:

```
XLR MT                  Data engineering       Evaluation
   ↓                       ↓                      ↓
ZhuangBench             Agentic Data Eng.      LLM-judge
(benchmark              (paradigm exists,      reliability
exists, no              no real instance)      insufficient
fine-tuning)                                   (protocol needed)
   └───────────────────────┴──────────────────────┘
                           ↓
                      A linguistically-guided data-engineering
                      instance on a real language (judgment layer
                      automated; the position of this work)
```

**This work does not claim**: a new paradigm, a new benchmark, or a new model architecture.

**This work claims**:
1. A complete instance of agentic data engineering on a real extremely low-resource language (its criteria coming from the engineering of linguistic knowledge—a bidirectional dictionary and orthography/script-structure knowledge; including engineering effort and a list of failures)
2. On the same external benchmark, quantifying the ceiling of the fine-tuning route and correcting the existing judgement that "training-free methods approach fine-tuning of small models"
3. Documenting **7 failed experiments** and **6 evaluation pitfalls**, which are almost never published in comparable literature
4. Providing a "data-layer" solution that, together with HYGRAM (teaching-material layer) and automatic interlinear glossing (documentation layer), forms a complete path for extremely low-resource language technology

---

## References for this chapter

> Full bibliography in `论文_参考文献.md` (unified table for the whole book).

1. Zhang, C., Liu, X., Lin, J., & Feng, Y. (2024). Teaching Large Language Models an Unseen Language on the Fly. *Findings of ACL 2024*, 8783–8800. DOI: 10.18653/v1/2024.findings-acl.519
2. Vamvas, J., Pérez Prat, J., Heldstab, S., Fischer, D., Ahmadi, A., & Sennrich, R. (2026). Translation Asymmetry in LLMs as a Data Augmentation Factor: A Case Study for 6 Romansh Language Varieties. *Findings of EMNLP 2026*, 4837–4861. https://aclanthology.org/2026.findings-emnlp.230/
3. Umar, U. B., Bashir, S. A., & Mohammed, A. D. (2026). Anchoring the Judge: Curriculum-Based Adaptation and Reference-Anchored MQM for LLM-Based MT of an Unseen Low-Resource Language — A Case of Nupe. *LoResLM 2026*, 200–211. https://aclanthology.org/2026.loreslm-1.19/
4. *Exploring Autonomous Agentic Data Engineering for Model Specialization*. arXiv:2605.30407 (2026-05). https://arxiv.org/abs/2605.30407
5. Chitale, P., et al. (2026). UPDESH: Synthesizing Grounded Instruction Tuning Data for 13 Indic Languages. *ACL 2026 (Long)*, 37997–38041. https://aclanthology.org/2026.acl-long.1763/
6. OSASERI, R., & Usiobaifo, R. A. (2026). A Multi-Agent LLM Framework for Nigerian Language Data Engineering. *JETE* 8(3), 19–33.
7. Panahi, S., Nedumpozhimana, V., & Kelleher, J. (2026). SynthLLM: An LLM-based Scalable Synthetic Data Generation Pipeline for Low-Resource Languages. *LREC 2026*, 10776–10791. https://aclanthology.org/2026.lrec-1.844/
8. Tanzer, G., et al. (2024). A Benchmark for Learning to Translate a New Language from One Grammar Book (MTOB). *ICLR 2024*.
9. Christian, S. (2026). Creating Grammar Teaching Material for Endangered Languages with Hybrid Grammar Induction (HYGRAM). *Findings of ACL 2026*, 26628–26643. DOI: 10.18653/v1/2026.findings-acl.1327
10. *Hybrid Neural-LLM Pipeline for Morphological Glossing in Endangered Language Documentation: A Case Study of Jungar Tuvan*. *Field Matters 2026*. https://aclanthology.org/2026.fieldmatters-1.3/
11. *Indigenous Writing Systems Matter: Rethinking NLP beyond Alphabetic Bias through Script-Aware Modeling*. *ComputEL-9, 2026*. https://aclanthology.org/2026.computel-1.13/
12. Hettiarachchi, H., et al. (2026). Overview of the Second Workshop on Language Models for Low-Resource Languages (LoResLM 2026). *LoResLM 2026*, 651–661. DOI: 10.18653/v1/2026.loreslm-1.56
13. *Mitigating Translationese Bias in Multilingual LLM-as-a-Judge via Disentangled Information Bottleneck*. ICML 2026.
14. *Read it in Two Steps: Translating Extremely Low-Resource Languages with Code-Augmented Grammar Books* (ZhuangRules). ACL 2025. arXiv:2506.01796
15. Edunov, S., Ott, M., Auli, M., & Grangier, D. (2018). Understanding Back-Translation at Scale. *EMNLP 2018*.
16. Thompson, B., Gwinnup, J., Khayrallah, H., Duh, K., & Post, M. (2019). Overcoming Catastrophic Forgetting During Domain Adaptation of Neural Machine Translation. *NAACL 2019*.
