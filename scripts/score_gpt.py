# -*- coding: utf-8 -*-
"""Score the GPT-6.2-sol zero-shot predictions on the ZhuangBench 164 clean subset.

Input : eval/results/gpt_6.2_sol_predictions.jsonl  (one json per line: id/tag/output)
Output: eval/results/gpt_6.2_sol_scores.json        (overall + by difficulty)

Post-processing is applied to every system alike: drop leading markdown label
lines and keep only the first body block (the translation itself), discarding
model-added translator notes.

Usage:
    python scripts/score_gpt.py
"""
import collections
import json
import re
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
PRED = RESULTS / "gpt_6.2_sol_predictions.jsonl"
OUT = RESULTS / "gpt_6.2_sol_scores.json"

TEST = json.load(open(RESULTS / "ablation" / "zb_test_full_200.json", encoding="utf-8"))
CLEAN = set(json.load(open(RESULTS / "ablation" / "clean_ids_164.json", encoding="utf-8")))

preds = collections.defaultdict(dict)
for line in open(PRED, encoding="utf-8"):
    r = json.loads(line)
    if r.get("output"):
        preds[r["tag"]][r["id"]] = r["output"]

CJK_RUN = re.compile(r"[\u4e00-\u9fff]{4,}")
LABELISH = re.compile(r"(译文|翻译|壮文|壮语|中文|可译为|参考|如下)")


def clean_out(s):
    s = s.replace("\r", "").strip()
    s = re.sub(r"\*\*", "", s)
    s = re.sub(r"^#{1,4}\s*", "", s, flags=re.M)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", s) if b.strip()] or [s]

    def is_label(b):
        return len(b) <= 24 and bool(LABELISH.search(b))

    blocks = [b for b in blocks if not is_label(b)] or [s]
    body = re.sub(r"\s+", " ", blocks[0]).strip()
    body = re.sub(r"^(标准)?壮[语文](译文)?\s*[（(][^）)]{0,20}[）)]\s*[:：]?\s*", "", body)
    body = re.sub(r"^(标准)?壮[语文](译文)?\s*[:：]\s*", "", body)
    body = re.sub(r"^(译文|翻译|参考译文)\s*[:：]\s*", "", body)
    return body.strip().strip("“”\"'`").strip()


def score(ids, direction, refkey, tok):
    P = preds[direction]
    refs, hyps, bad = [], [], 0
    for i in ids:
        h = clean_out(P[i])
        refs.append(TEST[i][refkey])
        hyps.append(h)
        if direction == "zh2za" and CJK_RUN.search(h):
            bad += 1
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok, use_effective_order=True).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    return {"n": len(refs), "bleu": round(bleu, 2), "chrf": round(chrf, 2), "wrong_language": bad}


out = {}
for direction, refkey, tok in [("zh2za", "za", "13a"), ("za2zh", "zh", "zh")]:
    out[direction] = score(sorted(CLEAN), direction, refkey, tok)
    print(direction, out[direction])

by_diff = {}
for direction, refkey, tok in [("zh2za", "za", "13a"), ("za2zh", "zh", "zh")]:
    by_diff[direction] = {}
    for level in ("easy", "medium", "hard"):
        ids = sorted(i for i in CLEAN if TEST[i]["source"] == level)
        s = score(ids, direction, refkey, tok)
        by_diff[direction][level] = {"n": s["n"], "bleu": s["bleu"], "chrf": s["chrf"]}
out["by_difficulty"] = by_diff
out["_meta"] = {
    "model": "gpt-6.2-sol",
    "temperature": 0,
    "n_clean": len(CLEAN),
    "postprocess": "strip markdown bold/heading labels and translator notes; keep first body block",
    "endpoint": "OpenAI-compatible endpoint",
}
json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=2)
print("wrote", OUT.relative_to(ROOT))
