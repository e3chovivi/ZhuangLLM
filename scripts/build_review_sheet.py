#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a human-readable, side-by-side review sheet for linguists.

Output: eval/review/zhuangbench_164_review.html
  one row per test item: source, human reference, our model, and every
  baseline system's output, plus sentence-level chrF for each system.

Baseline predictions are read from eval/results/baselines/*.jsonl
({id, dir, model, condition, output}); see eval/results/baselines/README.md.

Usage: python scripts/build_review_sheet.py
"""
import html
import json
import os
import re
import sacrebleu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "eval", "results")
OUT = os.path.join(ROOT, "eval", "review", "zhuangbench_164_review.html")

TEST = json.load(open(os.path.join(RES, "ablation", "zb_test_full_200.json"), encoding="utf-8"))
CLEAN = sorted(json.load(open(os.path.join(RES, "ablation", "clean_ids_164.json"), encoding="utf-8")))

CJK_RUN = re.compile(r"[\u4e00-\u9fff]{4,}")
EXT_CHAR = re.compile(r"[\U00020000-\U0003FFFF\u3400-\u4DBF\uF900-\uFAFF]")
EXT_RUN = re.compile(r"[\U00020000-\U0003FFFF\u3400-\u4DBF\uF900-\uFAFF]{3,}")
LABELISH = re.compile(r"(译文|翻译|壮文|壮语|中文|可译为|参考|如下)")
GLM_CUTS = ("**词汇解析", "词汇解析", "**词义解析", "**逐词", "**原文对照", "**对照",
            "词汇对照", "词语对照", "词义对照", "**词汇", "**词语", "**注释", "**说明",
            "注：", "**注")


def clean_generic(s):
    """Same post-processing as scripts/score_gpt.py: drop label lines, keep first block."""
    s = (s or "").replace("\r", "").strip().replace("**", "")
    s = re.sub(r"^#{1,4}\s*", "", s, flags=re.M)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", s) if b.strip()] or [s]
    blocks = [b for b in blocks if not (len(b) <= 24 and LABELISH.search(b))] or [s]
    body = re.sub(r"\s+", " ", blocks[0]).strip()
    body = re.sub(r"^(标准)?壮[语文](译文)?\s*[（(][^）)]{0,20}[）)]\s*[:：]?\s*", "", body)
    body = re.sub(r"^(标准)?壮[语文](译文)?\s*[:：]\s*", "", body)
    body = re.sub(r"^(译文|翻译|参考译文)\s*[:：]\s*", "", body)
    return body.strip().strip("“”\"'`").strip()


def clean_glm(s):
    t = (s or "").strip()
    for cut in GLM_CUTS:
        if cut in t:
            t = t.split(cut)[0]
    t = re.sub(r"^\s*\*\*[^*\n]*\*\*\s*", "", t)
    t = re.sub(r"^\s*\*\*[^*\n]*：\*\*\s*", "", t)
    if "中文翻译" in t:
        t = t.split("中文翻译")[-1]
        t = re.sub(r"^\s*[：:\*\s]+", "", t)
    t = t.replace("**", "").strip()
    t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("|"))
    return clean_generic(t)


SYSTEMS = [
    # (key, display, condition or {direction: condition}, cleaner, file)
    ("ours", "本模型 70K (9B)", "plain", clean_generic, None),
    ("deepseek", "DeepSeek-v4-flash", "strict", clean_generic, "deepseek"),
    ("mimo", "MiMo-v2.6-flash", {"zh2za": "plain", "za2zh": "strict"}, clean_generic, "mimo"),
    ("qwen", "Qwen3.8-flash", "strict", clean_generic, "qwen38"),
    ("glm", "GLM-5.3-flash", "plain", clean_glm, "glm"),
    ("gpt", "GPT-6.2-sol", "plain", clean_generic, "gpt"),
]


def cond_of(cond, direction):
    return cond[direction] if isinstance(cond, dict) else cond


def load_preds():
    """Return {system_key: {direction: {id: cleaned_text}}}"""
    out = {k: {"zh2za": {}, "za2zh": {}} for k, *_ in SYSTEMS}
    # ours: 70K arm
    import tarfile, tempfile
    tgz = os.path.join(RES, "ablation", "scale_70000_pred.tar.gz")
    tmp = tempfile.mkdtemp(prefix="review_")
    with tarfile.open(tgz) as t:
        t.extractall(tmp)
    for d in ("zh2za", "za2zh"):
        p = os.path.join(tmp, "pred", f"{d}.jsonl")
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("output"):
                out["ours"][d][r["i"]] = pick_script_block(clean_generic(r["output"]), d)
    # baselines
    for key, disp, cond, cleaner, fname in SYSTEMS:
        if fname is None:
            continue
        for d in ("zh2za", "za2zh"):
            p = os.path.join(RES, "baselines", f"{fname}_{d}.jsonl")
            if not os.path.exists(p):
                continue
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r.get("output"):
                    out[key][d][r["id"]] = pick_script_block(cleaner(r["output"]), d)
    # gpt file is a single jsonl for both directions
    p = os.path.join(RES, "gpt_6.2_sol_predictions.jsonl")
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("output"):
            out["gpt"][r["tag"]][r["id"]] = pick_script_block(clean_generic(r["output"]), r["tag"])
    return out


def pick_script_block(text, direction):
    """Keep the block written in the target language (Zhuang for zh2za, Chinese for za2zh)."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text or "") if b.strip()]
    if not blocks:
        return ""
    if direction == "zh2za":
        ok = [b for b in blocks
              if len(re.findall(r"[A-Za-z]", b)) >= 4 and len(re.findall(r"[\u4e00-\u9fff]", b)) <= 3]
    else:
        ok = [b for b in blocks if len(re.findall(r"[\u4e00-\u9fff]", b)) >= 4]
    if ok:
        text = max(ok, key=len) if direction == "zh2za" else ok[0]
    else:
        text = blocks[0]
    text = re.sub(r"\s+", " ", text).strip()
    return text


def display_text(t):
    """Abbreviate rare CJK extension characters (unrenderable, not Zhuang)."""
    t = t or ""
    n_ext = len(EXT_CHAR.findall(t))
    non_space = len(re.sub(r"\s", "", t)) or 1
    if n_ext / non_space > 0.2:
        return f"〔整段为 CJK 扩展区字符，共 {n_ext} 字符，非壮文〕"
    return EXT_RUN.sub(lambda m: f"〔非壮文字符×{len(m.group(0))}〕", t)


def sent_chrf(hyp, ref):
    if not hyp:
        return 0.0
    return round(sacrebleu.sentence_chrf(hyp, [ref]).score, 1)


def render(direction, preds):
    src_key, ref_key = ("zh", "za") if direction == "zh2za" else ("za", "zh")
    label = "中 → 壮" if direction == "zh2za" else "壮 → 中"
    cards = []
    for i in CLEAN:
        item = TEST[i]
        ref = item[ref_key]
        lines = []
        scores = {}
        for key, disp, cond, *_ in SYSTEMS:
            cond = cond_of(cond, direction)
            hyp = preds[key][direction].get(i, "")
            scores[key] = sent_chrf(hyp, ref)
            note = ""
            if direction == "zh2za" and EXT_CHAR.search(hyp):
                note = ' <span class="flag">输出为非壮文字符序列</span>'
            elif direction == "zh2za" and CJK_RUN.search(hyp):
                note = ' <span class="flag">输出语言异常</span>'
            lines.append(
                f'<div class="row"><div class="lab">{disp}<span class="cond">{cond}</span>'
                f'<b class="sc s{int(scores[key] // 20)}">{scores[key]}</b></div>'
                f'<div class="out">{html.escape(display_text(hyp)) or "<i>（无输出）</i>"}{note}</div></div>')
        cards.append(
            f'<div class="item" data-diff="{item["source"]}">'
            f'<div class="head"><span class="iid">#{i}</span>'
            f'<span class="diff d-{item["source"]}">{item["source"]}</span>'
            f'<span class="ours">本模型 chrF <b>{scores["ours"]}</b></span></div>'
            f'<div class="row"><div class="lab">原文</div><div class="out src">{html.escape(item[src_key])}</div></div>'
            f'<div class="row"><div class="lab">人工参考</div><div class="out ref">{html.escape(ref)}</div></div>'
            + "".join(lines) + '</div>')
    return (f'<h2 id="{direction}">{label}（{len(CLEAN)} 题，去污染子集）</h2>'
            f'<div class="cards">{"".join(cards)}</div>')


CSS = """
body{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;margin:0;padding:24px 32px;background:#f6f6f4;color:#1a1a1a;line-height:1.55}
h1{font-size:22px;margin:0 0 6px}h2{font-size:17px;margin:44px 0 12px;padding-bottom:6px;border-bottom:2px solid #ddd}
.meta{color:#666;font-size:13px;margin-bottom:16px}
table.sum{width:auto;min-width:520px;margin-bottom:8px;border-collapse:collapse;font-size:13px;background:#fff}
table.sum th,table.sum td{border:1px solid #e3e3e3;padding:5px 10px}
table.sum thead th{background:#f2f2f2;text-align:left}
table.sum td.num{text-align:right;font-variant-numeric:tabular-nums}
.cards{display:flex;flex-direction:column;gap:14px;max-width:1200px}
.item{background:#fff;border:1px solid #e3e3e3;border-radius:6px;padding:10px 14px}
.head{display:flex;gap:14px;align-items:baseline;font-size:12px;color:#888;margin-bottom:6px}
.iid{font-weight:700;color:#333}.diff{font-weight:700}
.ours{margin-left:auto;color:#333}
.row{display:flex;gap:12px;padding:3px 0;border-top:1px dashed #eee;font-size:14px}
.row:first-of-type{border-top:none}
.lab{flex:0 0 132px;font-size:12px;color:#777;text-align:left}
.lab .cond{color:#aaa;margin-left:4px;font-size:11px}
.lab .sc{float:right;font-size:11px;padding:0 5px;border-radius:8px;background:#eee}
.out{flex:1;word-break:break-word}
.out.src{color:#444}.out.ref{color:#0b5cad}
.s0,.s1{background:#fde0dc!important;color:#b71c1c}.s2{background:#fff3cd!important;color:#8a6d00}.s3,.s4,.s5{background:#e3f2e3!important;color:#2e7d32}
.flag{color:#c62828;font-size:12px}
.d-easy{color:#2e7d32}.d-medium{color:#ef6c00}.d-hard{color:#c62828}
.toolbar{position:sticky;top:0;background:#f6f6f4;padding:8px 0;z-index:5;font-size:13px}
.toolbar button{margin-right:6px;padding:3px 10px;border:1px solid #ccc;background:#fff;border-radius:12px;cursor:pointer}
.toolbar button.on{background:#333;color:#fff;border-color:#333}
"""


def summary_table():
    off = json.load(open(os.path.join(RES, "zhuangbench_official.json"), encoding="utf-8"))
    rows = []
    for d, label in (("zh2za", "中 → 壮"), ("za2zh", "壮 → 中")):
        rows.append(f'<tr><th colspan="4">{label}</th></tr>')
        for r in off["results"][d]["clean"]:
            rows.append(
                f'<tr><td>{html.escape(r["model"])}</td><td>{r.get("condition", "")}</td>'
                f'<td class="num">{r["n"]}</td>'
                f'<td class="num">{r["bleu"]:.2f} / {r["chrf"]:.2f}</td></tr>')
    return ('<h2>语料级结果（论文主表，权威口径）</h2>'
            '<table class="sum"><thead><tr><th>系统</th><th>提示条件</th><th>n</th>'
            '<th>BLEU / chrF</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
            '<div class="meta">下表逐句对照中的 chrF 由本表统一后处理重新计算，可能与语料级主表存在小幅差异（通常小于 2 chrF）；'
            '语料级数字以主表为准。</div>')


def write_csv(preds):
    """Wide-format CSV for spreadsheet review (UTF-8 with BOM for Excel)."""
    import csv
    path = os.path.join(os.path.dirname(OUT), "zhuangbench_164_review.csv")
    keys = [k for k, *_ in SYSTEMS]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        head = ["id", "direction", "difficulty", "source", "reference"]
        head += [disp for _, disp, *_ in SYSTEMS]
        head += ["chrf_" + k for k in keys]
        w.writerow(head)
        for d, (src_key, ref_key) in (("zh2za", ("zh", "za")), ("za2zh", ("za", "zh"))):
            for i in CLEAN:
                item = TEST[i]
                ref = item[ref_key]
                row = [i, d, item["source"], item[src_key], ref]
                row += [preds[k][d].get(i, "") for k in keys]
                row += [sent_chrf(preds[k][d].get(i, ""), ref) for k in keys]
                w.writerow(row)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


def main():
    preds = load_preds()
    if "--check" in os.sys.argv:
        for d, refkey, tok in [("zh2za", "za", "13a"), ("za2zh", "zh", "zh")]:
            print("==", d)
            for key, disp, cond, *_ in SYSTEMS:
                cond = cond_of(cond, d)
                ids = [i for i in CLEAN if preds[key][d].get(i)]
                hyps = [preds[key][d][i] for i in ids]
                refs = [TEST[i][refkey] for i in ids]
                b = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok, use_effective_order=True).score
                c = sacrebleu.corpus_chrf(hyps, [refs]).score
                print(f"  {disp:22s} {cond:6s} n={len(ids):3d} B={b:6.2f} C={c:6.2f}")
    write_csv(preds)
    body = summary_table() + render("zh2za", preds) + render("za2zh", preds)
    doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>ZhuangBench 164 题逐句对照表</title><style>{CSS}</style></head><body>
<h1>ZhuangBench 164 题逐句对照表（Zh–Za）</h1>
<div class="meta">每格右上角为该句 chrF（句级，仅用于快速定位差异，不等同于论文的语料级指标）。
右侧为各系统译文原文。基线取论文主表所用提示条件（strict / plain）。<br>
用途：供语言学者逐句核对译文的忠实度、术语与语法，不依赖任何代码环境。</div>
<div class="toolbar">难度筛选：<button data-f="all" class="on">全部</button>
<button data-f="easy">easy</button><button data-f="medium">medium</button><button data-f="hard">hard</button></div>
{body}
<script>
document.querySelectorAll('.toolbar button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('.toolbar button').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');const f=b.dataset.f;
  document.querySelectorAll('.item').forEach(it=>{{
    it.style.display=(f==='all'||it.dataset.diff===f)?'':'none';}});
}});
</script>
</body></html>"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
