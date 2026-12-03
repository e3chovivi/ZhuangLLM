# -*- coding: utf-8 -*-
"""
训练集课程重排：词汇 → 短句 → 中句 → 长句
==========================================
依据：第二语言习得理论的"自然顺序假说"（Krashen）——规则按可预示的顺序习得，
先掌握词汇再理解语篇更有效。本项目把它落到训练数据的**排列顺序**上。

这不是把数据变多，而是把同一批数据换个顺序喂给模型。
原型阶段记录"直接喂 6.2 万条无法拟合（Loss 卡 1.1），按词汇→短句→长句
重组后 3 天拟合（Loss 0.42）"——本轮用显式脚本把这个顺序固化下来，可复现。

分级规则（按 assistant 答案的字符长度，优先看中文侧；无中文则看壮文词数）：
  1. vocabulary   词典类（问句含"的意思"/"怎么读"，或答案 ≤ 12 字）
  2. short        ≤ 40 字
  3. medium       41–120 字
  4. long         > 120 字（含整篇、写作、续写）

输出：
  curriculum/train_curriculum.jsonl   按 1→4 顺序拼接的全量训练文件
  curriculum/manifest.json            每级条数、字符数、来源文件名
  curriculum/ 下另有各分级的独立文件，便于做消融

用法：
  python _build_curriculum.py
  python _build_curriculum.py --include-augment   # 把同义增强数据也并进去
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 数据目录：默认当前工作目录，可用环境变量 ZHUANG_DATA_DIR 指定。
# 需要放置：train_data/、train_data/augment/（可选，可用 ZHUANG_TRAIN_DIR / ZHUANG_AUGMENT_DIR 覆盖）
BASE = os.environ.get("ZHUANG_DATA_DIR", os.getcwd())
SRC = os.environ.get("ZHUANG_TRAIN_DIR", os.path.join(BASE, "train_data"))
AUG = os.environ.get("ZHUANG_AUGMENT_DIR", os.path.join(BASE, "train_data", "augment"))
OUT = os.path.join(BASE, "curriculum")
os.makedirs(OUT, exist_ok=True)

LEVELS = ("1_vocabulary", "2_short", "3_medium", "4_long")

CJK = set(range(0x4E00, 0x9FFF + 1))


def assistant_text(rec):
    for m in reversed(rec.get("conversations", [])):
        if m.get("role") == "assistant":
            return m.get("content", "") or ""
    return ""


def user_text(rec):
    for m in rec.get("conversations", []):
        if m.get("role") == "user":
            return m.get("content", "") or ""
    return ""


def cjk_len(s):
    return sum(1 for ch in s if ord(ch) in CJK)


def zhuang_word_count(s):
    return len([w for w in s.split() if any(c.isalpha() for c in w)])


def level_of(rec, src_name):
    """返回 (级别名, 依据说明)。"""
    ans = assistant_text(rec)
    q = user_text(rec)

    # 词典类：来源目录或问句特征
    if "01_词典" in src_name:
        return LEVELS[0], "词典条"
    if any(k in q for k in ("的意思", "怎么读", "是什么词", "翻译这个单词")):
        return LEVELS[0], "词汇问句"

    # 长度以中文答案为准；无中文（纯壮语写作）用壮文词数折算
    n_cjk = cjk_len(ans)
    if n_cjk == 0:
        n_cjk = zhuang_word_count(ans) * 1.6   # 壮文 1 词 ≈ 1.6 汉字的信息量
    if n_cjk <= 12:
        return LEVELS[0], f"答案≤12字（{n_cjk:.0f}）"
    if n_cjk <= 40:
        return LEVELS[1], f"答案≤40字（{n_cjk:.0f}）"
    if n_cjk <= 120:
        return LEVELS[2], f"答案≤120字（{n_cjk:.0f}）"
    return LEVELS[3], f"答案>120字（{n_cjk:.0f}）"


def iter_files():
    for root, _, names in os.walk(SRC):
        for n in sorted(names):
            if n.endswith(".jsonl"):
                yield os.path.join(root, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-augment", action="store_true")
    args = ap.parse_args()

    buckets = defaultdict(list)
    by_source = defaultdict(Counter)
    read_err = 0
    total = 0

    files = list(iter_files())
    if args.include_augment and os.path.isdir(AUG):
        files += [os.path.join(AUG, n) for n in ("synonym.jsonl", "antonym.jsonl")
                  if os.path.exists(os.path.join(AUG, n))]

    for path in files:
        rel = os.path.relpath(path, BASE)
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    read_err += 1
                    continue
                lv, why = level_of(rec, rel)
                buckets[lv].append(rec)
                by_source[lv][rel] += 1
                total += 1

    manifest = {"total": total, "read_errors": read_err, "levels": {}}
    ordered = []
    for lv in LEVELS:
        rows = buckets[lv]
        chars = sum(len(assistant_text(r)) for r in rows)
        manifest["levels"][lv] = {
            "records": len(rows),
            "assistant_chars": chars,
            "sources": dict(by_source[lv]),
        }
        with open(os.path.join(OUT, f"{lv}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ordered.extend(rows)
        print(f"{lv}: {len(rows):>7,} 条 / {chars:>10,} 字")

    with open(os.path.join(OUT, "train_curriculum.jsonl"), "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest["ordered_total"] = len(ordered)
    manifest["note"] = ("按 1_vocabulary → 2_short → 3_medium → 4_long 顺序拼接；"
                        "分级依据见 _build_curriculum.py 的 level_of()")
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n合计 {len(ordered):,} 条（读取失败 {read_err}）")
    print(f"输出: {OUT}")


if __name__ == "__main__":
    main()
