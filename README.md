# Human-Feedback-Driven Agentic Data Engineering for Zhuang–Chinese Translation

**ZhuangLLM** — code, data and evaluation suite. Preprint / technical report, not peer-reviewed.

[中文](README.zh.md) | English

---

Zhuang has roughly 16 million speakers, but oral and written use are markedly asymmetric: many people speak it fluently, while relatively few command the Zhuang orthography well enough to read, write, and translate between Zhuang and Chinese. For a low-resource language this means very limited expert labour is available: the constraint is not a lack of native speakers, but a shortage of people able to convert spoken language into written text and then into parallel corpora.

Existing human-written text is the main source of reference translations. Such text was produced for reading rather than for parallel-corpus construction, so it requires additional structuring before use in training: version identification, language identification, paragraph-boundary determination, character and alignment verification, and per-item quality grading. The difficulty is not that no one can make these judgments, but that every judgment requires someone literate in Zhuang; such people are few, so the unit cost is high and manual processing does not scale. Meanwhile, if a model is asked to rewrite and generate target sentences, its output has no independent criterion to check against, and errors enter the training set unverified.

The purpose of that labour is not data cleaning as such, but training a model that translates between Zhuang and Chinese, so that the language can share in the capabilities of current LLMs. This work defines the human role as **standard-setter and feedback provider** and assigns the repetitive, high-volume judgments to agents: 4,455 source documents (25.02M characters) → 149,224 training items → one 9B translation model; 213 scripts (~27,900 lines), one 24GB GPU, ~¥800. Every number below is reproducible.

## 1. The problem: widespread spoken use, limited capacity for written translation

The bottleneck in Zhuang–Chinese translation is not whether anyone can judge, but that too few people can, at too high a unit cost — so existing text cannot be reliably converted into trainable, auditable data:

- **Oral–written asymmetry.** About 16 million people use Zhuang, but relatively few command the written script well enough to read, write and translate. The missing resource is not native speakers, but the scarce labour able to turn spoken language into written, digital data — a general constraint for low-resource languages.
- **Source text not organized as a parallel corpus.** Across 4,455 raw documents, Zhuang titles, Chinese titles and Zhuang bodies are interleaved; versions and paragraph boundaries must be determined document by document, so the text cannot be used directly as sentence-aligned samples.
- **Judgment-intensive, hence costly.** Every document must be judged for language, alignment and quality, and every judgment requires a Zhuang-literate person; with so few such people, line-by-line processing does not scale.
- **Generation is not auditable.** When a model rewrites and generates targets, the output has no independent criterion to check against, and errors are fixed into the training set unverified.

**Limitations of existing approaches.** Manual item-by-item processing is bounded by the number of people literate in Zhuang. Direct prompting of general-purpose LLMs lacks Zhuang–Chinese parallel data and orthographic constraints; on our test set the Chinese→Zhuang chrF of the two API baselines is 35.66–40.65. Having a model generate target sentences leaves no independently checkable criterion.

**Contributions.**

- **Method.** A human-feedback-driven agentic data-engineering pipeline: the judgment layer emits only verifiable labels and booleans, the generation layer is anchored in human text, and 79.3% of training targets involve no model.
- **Model.** A 9B Zhuang–Chinese translation model reaching 62.76 chrF on Chinese→Zhuang, +19.19 over the direct-prompting baseline (95% CI [17.07, 21.41]).
- **Artifacts.** Two human-reference test sets, 292 Zhuang–Chinese grammar rules, all predictions and scoring scripts, and seven negative results.

The question is therefore not whether humans are involved, but where in the pipeline their involvement belongs.

One step further: why spend that labour at all? Because the goal is a model, not clean data — one that brings low-resource translation into the capability range of current LLMs instead of leaving it as manual, line-by-line work. Data engineering is the instrument; the model is the deliverable.

## 2. Method: humans set standards and give feedback; agents carry the throughput

Data engineering is the instrument, not the goal. The goal is a usable Zhuang–Chinese translation model; the method adopted to reach it is **agentic data engineering**: humans set standards and provide feedback, agents execute, and the model is the learner.

| Layer | Actor | Responsibility | Auditability |
|---|---|---|---|
| Judgment | Agent | Language ID, semantic alignment, quality checks — **labels, indices and booleans only** | Criteria derive from linguistic knowledge (orthography, dictionaries, Zhuang–Chinese script differences) and can be cross-checked independently |
| Generation | Human text | Core training targets anchored to human originals | 79.3% (118,342/149,224) of training targets involve no model; 89.7% of answers are human originals |
| Decision | Human | Source selection, spot checks, overturning a failed pipeline, fixing the evaluation protocol | All 14 human interventions listed; **2 of them corrected AI blind spots** |

Human involvement is not formalistic review; it changed outcomes materially:

- **Rebuilt the semantic alignment.** Human QC found a high rate of paragraph-level Zhuang–Chinese mismatch, and the alignment pipeline was rebuilt from scratch (6 iterations).
- **Corrected the evaluation.** While examining za→zh capability, a test-set leak was found and a leak-free benchmark rebuilt; otherwise the headline result would have been inflated.
- The remaining interventions — source selection, removal of two contaminated data blocks (9,668 items), spot-checking 69 aligned pairs (9 mismatched documents removed), adding the GLM baseline, and model selection across v1–v11 — are documented individually.

Every agent output must be verifiable against an independent criterion. That is the fundamental difference from free generation: one judgment costs about **40 tokens per document**, rewriting costs about **4,000**. Beyond cost, what matters is whether the claim **can be falsified**.

Where model generation is unavoidable (a controlled distillation supplement), its share is disclosed: 10.3% (15,441/149,224) of answers are model-generated; at file level, 20.7% of files derive from distillation, but half of those answers remain human Zhuang originals.

The pipeline constructs 149,224 training items (+114 augmentation = 149,338) from 4,455 source documents (25.02M characters), using 213 scripts (~27,900 lines).

![Data-engineering pipeline](figs/fig1_pipeline.png)

*Colours denote data provenance: blue = human-written or human-decided, orange = AI judgment (labels only), red = AI-generated (controlled distillation only).*

## 3. Results: the trained model (164-item decontaminated subset of ZhuangBench)

| Model | zh→za BLEU / chrF | za→zh BLEU / chrF |
|---|---|---|
| **Ours, 70K single run (9B)** | **34.72 / 62.76** | 45.90 / 39.67 |
| Ours, v10 multi-round (9B) | 28.95 / 60.17 | 46.06 / 40.03 |
| GPT-6.2-sol | 10.02 / 40.80 | 41.66 / 37.96 |
| DeepSeek-v4-flash | 11.27 / 40.40 | 47.57 / 41.92 |
| GLM-5.3-flash | 9.52 / 40.65 | 42.65 / 40.45 |
| MiMo-v2.6-flash | 0.06 / 9.81 | 32.26 / 28.05 |
| Qwen3.8-flash | 0.55 / 21.81 | 18.58 / 16.92 |

![Model comparison](figs/fig5_model_comparison.png)

*BLEU and chrF on the same 164-item decontaminated subset. Baselines use the better of two prompting conditions (strict / plain) by chrF, a setting that favours the baselines. GPT-6.2-sol outputs were post-processed uniformly (Markdown labels and translator notes removed, first body block kept); 6 of 164 zh→za outputs were Chinese rather than Zhuang. GLM had 163 (zh→za) and 161 (za→zh) valid outputs. The Qwen3.5-9B base model scores near-zero BLEU zero-shot on this set (internal measurement).*

**Chinese→Zhuang:** the 9B model's chrF is higher than every general-purpose model compared here in all three difficulty bands. Paired bootstrap vs GLM: **+19.19 chrF** (95% CI [17.07, 21.41], p<0.001); the per-band gains are +16.00 / +19.81 / +20.61 chrF (easy / hard / medium), all p<0.001.

**Zhuang→Chinese:** no detectable difference overall (MDE ≈3.8 chrF) — but this is not "equivalence", and we do not report it as a win. On the medium band the model lags DeepSeek's strict prompt by 5.25 chrF (p=0.005).

**Scaling:** a clean single 70K run adds +2.59 chrF over v10 (95% CI [+0.58, +4.80], p=0.011). The earlier "20K saturation" was a measurement failure, not a capability ceiling.

**Cost:** roughly ¥800 in total — about ¥300 of DeepSeek API calls for data construction and about ¥500 of rented GPU time, on a single 24GB card with QLoRA.

## 4. What you can reuse

- **A parameterized pipeline** (`data_pipeline/`) for punctuation alignment and corpus construction on any parallel corpus of the same shape.
- **Two human-reference test sets**: 222 items Zhuang→Chinese and 98 items Chinese→Zhuang (public versions; 226/100 internal, 6 items withheld for privacy). Substring-level decontaminated against training data.
- **292 Zhuang–Chinese grammar rules** (`rules/grammar_rules.jsonl`), usable as prompts, constraints, or evaluation criteria.
- **All predictions and scoring code** (`eval/results/`, `scripts/score_release.py`, `scripts/score_gpt.py`, `scripts/make_fig5.py`) — recompute every number and figure in this README with one command.
- **A sentence-by-sentence review sheet** (`eval/review/zhuangbench_164_review.html`): for each of the 164 clean items, the source, human reference, our output, and five baseline outputs side by side, with sentence-level chrF. It is a single offline HTML file, so a linguist can audit it without running any code; raw baseline outputs are in `eval/results/baselines/`.
- **Two retrieval models** released as weights on Hugging Face, both Apache-2.0: [`ZhuangLLM-embedding`](https://huggingface.co/e3chovivi/ZhuangLLM-embedding) (Zhuang→Chinese sentence retrieval; Recall@10 from 1.3% zero-shot to 68.4%) and [`ZhuangLLM-reranker`](https://huggingface.co/e3chovivi/ZhuangLLM-reranker) (re-orders retrieved candidates; Recall@1 0.507→0.663). Neither can generate text — they are analysis tools for your own corpus.
- **A full negative-results inventory** — the part most papers delete.

## 5. Negative results are part of the deliverable

Seven approaches we tried and rejected, with numbers:

| # | Attempt | Outcome |
|---|---|---|
| 1 | Back-translation from a weak self-trained model (v7) | Degraded quality |
| 2 | Monolingual continued pretraining (v8) | Degraded quality |
| 3 | Lexicon-injection prompting (2×2 four-arm) | Hurt both the fine-tuned and the API model |
| 4 | Vector-retrieval reference injection | No gain end-to-end; significantly negative on near-duplicate subset |
| 5 | Antonym substitution | Only 3 of the generated pairs were valid |
| 6 | Mechanical paragraph pairing | 20 of 69 sampled pairs wrong (29%) |
| 7 | Training-format drift (v11) | Correct new data still caused capability regression |

If you are building data for a low-resource language, these are cheaper to read than to rediscover.

## 6. Limits and roadmap

- **No human evaluation yet.** The Ref-Anchor-MQM protocol is designed but not run; it will be released as a later version.
- No random-sample control at equal data size.
- Decontamination is exact-substring only; the in-house test sets are same-domain, not truly out-of-domain.
- 100K/140K training points untested; single language, single model scale.
- The translation model (9B adapter) is not released; its evaluation is fully reproducible from the predictions and test sets shipped here.
- Retrieval weights are released; their model cards state the exact evaluation protocol and its limits.
- Full construction and training scripts are available on request; this release ships the portable scoring code, predictions, and test sets.

## 7. Reproduce

```bash
pip install -r requirements.txt

# Main table: 164-item clean subset, 5k / 20k / 70k arms
python scripts/score_release.py --benchmark --arm 70k

# In-house test sets (public 222 / 98)
python scripts/score_release.py --selfbuilt

# Model-comparison figure and GPT-6.2-sol scores
python scripts/make_fig5.py
python scripts/score_gpt.py

# Rebuild the sentence-level review sheet (HTML)
python scripts/build_review_sheet.py
```

## 8. Repository map

```
paper/                 full manuscripts (Chinese canonical; English working translation)
paper/zh, paper/en/    chapter snapshots
data/test_sets/        human-reference test sets + decontamination notes
data_pipeline/         parameterized construction scripts
rules/                 292 Zhuang–Chinese grammar rules
eval/results/          predictions, ablations, official scores; baselines/ holds per-item baseline outputs
eval/review/           sentence-level review sheet (HTML, for human reading)
scripts/               scoring, figure, and review-sheet scripts
figs/                  figures used by the paper
docs/                  engineering logs, lessons, evaluation notes
```

## License and citation

Code Apache-2.0; paper CC BY 4.0; in-house test sets for non-commercial research use (see `DATA_LICENSE.md`). Third-party content and takedown: `NOTICE.md`; sources: `SOURCES.md`.

```bibtex
@misc{zhuangllm_2026,
  title  = {Human-Feedback-Driven Agentic Data Engineering for Zhuang–Chinese Translation},
  author = {Anonymous},
  year   = {2026},
  note   = {Preprint / technical report, not peer-reviewed},
  url    = {https://github.com/e3chovivi/ZhuangLLM}
}
```
