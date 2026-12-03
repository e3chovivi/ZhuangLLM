---
language:
  - zha
  - zh
license: apache-2.0
base_model: Qwen/Qwen3-Embedding-0.6B
tags:
  - sentence-transformers
  - embedding
  - cross-lingual
  - low-resource
  - zhuang
library_name: sentence-transformers
pipeline_tag: sentence-similarity
---

# ZhuangLLM-embedding

A cross-lingual sentence embedding model for **Zhuang (Vahcuengh) → Chinese** retrieval, fine-tuned from `Qwen/Qwen3-Embedding-0.6B`.

> 中文一句话：这是壮语↔汉语的句向量模型，只做检索，不生成任何文字。

## Why it exists

No public embedding model retrieves Zhuang sentences. In our evaluation, zero-shot Qwen3-Embedding-0.6B and BGE-M3 both scored **≤1.3% Recall@10** on Zhuang queries against a Chinese pool — effectively random. After fine-tuning on 14,294 aligned Zhuang–Chinese sentence pairs, Recall@10 reaches **68.4%**.

## Evaluation

Protocol: 152 Zhuang queries, 5,152-sentence Chinese pool (152 positives from 7 time-isolated held-out articles + 5,000 distractor sentences from training material). Strict hit@k, single run.

| Model | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| BGE-M3 (zero-shot) | 0.0 | 1.3 | 1.3 | 0.0067 |
| Qwen3-Embedding-0.6B (zero-shot) | 0.0 | 0.7 | 0.7 | 0.0063 |
| Qwen3-Embedding-0.6B (instruct, zero-shot) | 0.0 | 1.3 | 2.6 | 0.0088 |
| **ZhuangLLM-embedding (this model)** | **50.7** | **62.5** | **68.4** | **0.564** |

Train-set sanity check: R@10 = 96.0% (not a generalization number).

Re-verification of the released weights (single CPU run, same protocol): R@1 0.507 / R@5 0.625 / R@10 0.684 / MRR 0.561 — consistent with the table above.

## Training

| Item | Value |
|---|---|
| Base | Qwen3-Embedding-0.6B (595.8M params, bf16) |
| Data | 14,294 aligned Zhuang–Chinese sentence pairs |
| Objective | contrastive, in-batch negatives |
| Epochs / LR / batch | 2 / 2e-5 / 16 |
| Hardware | 1 × 24 GB GPU, ~16 min |

The parallel corpus is **not** redistributed (copyright). Only the weights are released.

## Intended use

- Retrieval / alignment over **your own** Zhuang–Chinese corpus.
- Semantic similarity as an auxiliary quality signal when auditing translations.
- Research on cross-lingual retrieval for extremely low-resource languages.

## Limitations — read before using

1. **No generation ability.** The model has no LM head; it returns a vector, never text.
2. **Domain-specific and small-scale evaluation.** 152 queries, one run, one corpus domain (news/essays). Numbers are in-domain; do not treat them as general retrieval quality.
3. **Useless without a corpus.** The model encodes Zhuang sentences; if you have no Zhuang text to search, it does nothing for you.
4. **Not a translation booster.** In our end-to-end test, injecting retrieved references did **not** improve a fine-tuned 9B translator (and was significantly negative on near-neighbour subsets). This model is a retrieval/analysis artifact, not a drop-in MT upgrade.
5. Zhuang orthography varies (standard Vahcuengh vs. local variants); performance on non-standard spellings is untested.

## License

Apache-2.0, inherited from the base model.

## Citation

```bibtex
@misc{zhuangllm_embedding_2026,
  title  = {ZhuangLLM-embedding: Cross-lingual Zhuang-Chinese Sentence Embeddings},
  author = {Anonymous},
  year   = {2026},
  url    = {https://github.com/e3chovivi/ZhuangLLM}
}
```
