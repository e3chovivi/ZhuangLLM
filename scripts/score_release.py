#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable scoring wrapper for the public release.

Examples:
  python scripts/score_release.py --benchmark --arm 70k
  python scripts/score_release.py --benchmark --pred-dir /tmp/pred
  python scripts/score_release.py --selfbuilt

Dependencies: sacrebleu>=2.6.
"""
import argparse
import json
import os
import sys
import tarfile
import tempfile

import sacrebleu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABLATION = os.path.join(ROOT, "eval", "results", "ablation")
SELFBUILT = os.path.join(ROOT, "eval", "results", "selfbuilt")
TESTS = os.path.join(ROOT, "data", "test_sets")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_pred(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        out[r.get("id") or r.get("i")] = r.get("output") or ""
    return out


def score(hypotheses, references, tokenize):
    bleu = sacrebleu.corpus_bleu(
        hypotheses, [references], tokenize=tokenize, use_effective_order=True
    ).score
    chrf = sacrebleu.corpus_chrf(hypotheses, [references]).score
    return {"n": len(hypotheses), "bleu": round(bleu, 2), "chrf": round(chrf, 2)}


def score_benchmark(arm=None, pred_dir=None):
    test = json.load(open(os.path.join(ABLATION, "zb_test_full_200.json"), encoding="utf-8"))
    clean = set(json.load(open(os.path.join(ABLATION, "clean_ids_164.json"), encoding="utf-8")))
    if pred_dir is None:
        if not arm:
            raise SystemExit("--benchmark requires --arm 5k|20k|70k or --pred-dir")
        tgz = os.path.join(ABLATION, f"scale_{ {"5k":"5000","20k":"20000","70k":"70000"}[arm] }_pred.tar.gz")
        tmp = tempfile.mkdtemp(prefix="zhuang_release_")
        with tarfile.open(tgz) as t:
            t.extractall(tmp)
        pred_dir = os.path.join(tmp, "pred")
    result = {}
    for direction, refkey, tok in [("zh2za", "za", "13a"), ("za2zh", "zh", "zh")]:
        p = os.path.join(pred_dir, f"{direction}.jsonl")
        if not os.path.exists(p):
            result[direction] = {"error": "missing " + p}
            continue
        pred = read_pred(p)
        ids = sorted(i for i in clean if i in pred)
        hs = [pred[i] for i in ids]
        rs = [test[i][refkey] for i in ids]
        result[direction] = score(hs, rs, tok)
    return result


def score_selfbuilt():
    z100 = read_jsonl(os.path.join(TESTS, "zhuangbench_ours_zh2za_100.jsonl"))
    z226 = read_jsonl(os.path.join(TESTS, "zhuangbench_ours_zw2zh_226.jsonl"))
    tgz = os.path.join(SELFBUILT, "selfbuilt_results.tar.gz")
    tmp = tempfile.mkdtemp(prefix="zhuang_selfbuilt_")
    with tarfile.open(tgz) as t:
        t.extractall(tmp)
    result = {}
    for arm in ("v10", "70k"):
        # zh2za: prediction ids match the test-set ``id`` field
        pred = read_pred(os.path.join(tmp, f"{arm}_zh2za.jsonl"))
        ids = [r["id"] for r in z100 if r["id"] in pred]
        refs = {r["id"]: r["ref_za"] for r in z100}
        result[f"{arm}_zh2za"] = score([pred[i] for i in ids], [refs[i] for i in ids], "13a")
        # za2zh: prediction ids match the test-set ``id_code`` field
        pred = read_pred(os.path.join(tmp, f"{arm}_za2zh.jsonl"))
        ids = [r["id_code"] for r in z226 if r["id_code"] in pred]
        refs = {r["id_code"]: r["zh"] for r in z226}
        result[f"{arm}_za2zh"] = score([pred[i] for i in ids], [refs[i] for i in ids], "zh")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--selfbuilt", action="store_true")
    ap.add_argument("--arm", choices=["5k", "20k", "70k"])
    ap.add_argument("--pred-dir")
    ap.add_argument("--out")
    args = ap.parse_args()
    if not args.benchmark and not args.selfbuilt:
        ap.error("choose --benchmark and/or --selfbuilt")
    result = {}
    if args.benchmark:
        result["benchmark"] = score_benchmark(args.arm, args.pred_dir)
    if args.selfbuilt:
        result["selfbuilt"] = score_selfbuilt()
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
