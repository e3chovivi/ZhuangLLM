# -*- coding: utf-8 -*-
"""Score a clean prediction dir on the 164-question clean subset."""
import argparse, json, os, sys
import sacrebleu

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--clean-ids", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    T = json.load(open(args.test, encoding="utf-8"))
    clean = set(json.load(open(args.clean_ids)))
    result = {}
    for direction, refkey, tok in [("zh2za","za","13a"), ("za2zh","zh","zh")]:
        path = os.path.join(args.pred_dir, f"{direction}.jsonl")
        if not os.path.exists(path):
            result[direction] = {"error": "missing"}
            continue
        rs, hs = [], []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line); i = r["i"]
            if i not in clean: continue
            rs.append(T[i][refkey]); hs.append(r.get("output") or "")
        bleu = sacrebleu.corpus_bleu(hs, [rs], tokenize=tok, use_effective_order=True).score
        chrf = sacrebleu.corpus_chrf(hs, [rs]).score
        result[direction] = {"n": len(rs), "bleu": round(bleu,2), "chrf": round(chrf,2)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
