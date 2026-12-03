# Portable scoring scripts

## `score_release.py`

A thin wrapper around the release prediction files. Requires `sacrebleu>=2.6`.

```bash
# ZhuangBench 164-item clean subset: 5k / 20k / 70k
python scripts/score_release.py --benchmark --arm 5k
python scripts/score_release.py --benchmark --arm 20k
python scripts/score_release.py --benchmark --arm 70k

# In-house public test sets (98 / 222 after privacy withholding)
python scripts/score_release.py --selfbuilt

# Custom prediction directory (must contain zh2za.jsonl and za2zh.jsonl)
python scripts/score_release.py --benchmark --pred-dir /tmp/pred
```

Tokenisation: `tokenize=13a` for Zhuang output, `tokenize=zh` for Chinese output; corpus BLEU uses `effective_order=True`; chrF is `sacrebleu.corpus_chrf`.

Scoring is limited to the released prediction files, so no experiment-specific tooling is required; dataset scope and known gaps are described in `PRIVACY_AND_RELEASE_NOTES.md`.

## `score_gpt.py`

Scores the released GPT-6.2-sol zero-shot predictions (`eval/results/gpt_6.2_sol_predictions.jsonl`) on the same 164-item clean subset and writes `eval/results/gpt_6.2_sol_scores.json` (overall + by difficulty band). Same post-processing and tokenisation as `score_release.py`.

```bash
python scripts/score_gpt.py
```

## `make_fig5.py`

Regenerates the model-comparison figure (README §3) from `eval/results/zhuangbench_official.json`, `eval/results/ablation/ablation_scores_2026-11-02.csv` and `eval/results/gpt_6.2_sol_scores.json`.

```bash
python scripts/make_fig5.py            # English labels -> figs/fig5_model_comparison.{png,pdf}
python scripts/make_fig5.py --lang zh  # Chinese labels -> figs/fig5_model_comparison.zh.{png,pdf}
```

`--lang zh` requires a CJK font (`Noto Sans CJK SC`); on a machine without it, install one or use the English labels.
