---
language:
  - zha
  - zh
license: apache-2.0
base_model: Qwen/Qwen3-Embedding-0.6B
tags:
  - cross-encoder
  - reranker
  - cross-lingual
  - low-resource
  - zhuang
library_name: transformers
pipeline_tag: text-ranking
---

# ZhuangLLM-reranker

A cross-encoder reranker for **Zhuang → Chinese translation-memory retrieval**, built on `ZhuangLLM-embedding` (itself fine-tuned from `Qwen/Qwen3-Embedding-0.6B`).

> 中文一句话：这是壮汉翻译记忆检索的**重排器**，只给「壮语句子—候选译文」这一对打分并排序，不生成任何文字。

## What it does

Given a Zhuang query and a set of candidate Chinese sentences already retrieved by the embedding model, it re-scores each pair and re-orders the candidates.

Pipeline position:

```
Zhuang query ──► ZhuangLLM-embedding (top-20 recall) ──► ZhuangLLM-reranker (re-order) ──► ranked candidates
```

## Evaluation

Protocol: the 383-group held-out test set (split by article, not by sentence; leakage check 0%). For each query the embedding model retrieves the full pool, the top-20 is handed to the reranker, and ranking metrics are computed on the re-ordered list. Single run.

| Reranking stage | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Embedding only (top-20 candidate pool) | 0.507 | 0.629 | 0.692 | 0.569 |
| **Embedding + this reranker** | **0.663** | **0.702** | **0.708** | **0.696** |

Dev-set AUC rises from 0.498 (untrained base) to **0.841**.

Shortcut checks:

| Ranking rule | R@1 |
|---|---:|
| Longer is better | 0.047 |
| Shorter is better | 0.084 |
| Random | 0.167 |
| **This reranker** | **0.663** |

Sorting by length is *worse* than random, so the score is not a length proxy.

## Architecture

| Item | Value |
|---|---|
| Backbone | Qwen3-Embedding-0.6B (28 layers, hidden 1024) |
| Head | `Qwen3ForSequenceClassification`, `num_labels = 1` |
| Pooling | last non-pad token |
| Score | `score = W · h` (single logit, `bias = None`) |
| Params / dtype | 595.8M / bfloat16 |
| Max positions | 32,768 (training used 256) |

## Score semantics — read this before setting a threshold

The model is trained with a **listwise softmax within a candidate group** (1 positive + 5 negatives competing). Therefore:

1. **Absolute values are not calibrated.** Raw logits are typically small in magnitude (head weights are small by construction); a score of `-3.0` or `+20.0` carries no meaning on its own.
2. **Only the relative order within one candidate set is meaningful.** Do not compare scores across queries, and do not pick a fixed cutoff — use `rank()` or `top_k`, or softmax within the group.
3. `score.bias` is absent; the head is linear only.

## Training

| Item | Value |
|---|---|
| Data | 3,398 train / 594 dev / 383 test groups, split by article |
| Negatives | other similar sentences from different articles, length-limited to 0.7–1.4× the positive |
| Loss | group-wise listwise cross-entropy on a single logit |
| Hyperparameters | batch 2, lr 2e-5, 3 epochs, bf16, gradient checkpointing, warmup 10%, wd 0.01 |
| Hardware | 1 × RTX 4090 24 GB, ~22 min |

## Usage

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder("e3chovivi/ZhuangLLM-reranker", max_length=256)
query = "Mwngz ndei, gij vah neix dwg vahcuengh."
cands = ["你好，这段话是壮语。", "今天天气很好。", "他说的是壮语。"]
scores = model.predict([(query, c) for c in cands])
# Compare ranks only, not absolute scores
print(sorted(zip(scores, cands), reverse=True))
```

## Limitations

1. **No generation ability.** It emits one score per pair; it cannot produce text and cannot be used as a translator.
2. **It reranks, it does not recall.** Any candidate the embedding model did not retrieve cannot be recovered. R@10 on the top-20 pool caps at 0.708.
3. **Task-specific.** It solves "is this the translation of this sentence" (translation memory). On the harder task "is this reference passage useful for translating that sentence", R@1 is only 0.376 even though the random baseline is 0.167 — the model does not do that job.
4. **Narrow evaluation.** 383 groups, one corpus domain (news and student essays), one run. Treat the numbers as in-domain.
5. Zhuang orthographic variants beyond standard Vahcuengh are untested.

## License

Apache-2.0, inherited from the base model.

## Citation

```bibtex
@misc{zhuangllm_reranker_2026,
  title  = {ZhuangLLM-reranker: A Cross-Encoder for Zhuang-Chinese Translation Memory},
  author = {Anonymous},
  year   = {2026},
  url    = {https://github.com/e3chovivi/ZhuangLLM}
}
```
