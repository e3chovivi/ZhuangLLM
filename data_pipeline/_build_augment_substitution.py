# -*- coding: utf-8 -*-
"""
双语同义/反义替换增强 v5（简单句 + 壮语侧替换 + 义项消歧，纯代码零大模型）
==========================================================================
设计反转（v1–v4 的教训）：

v1–v4 都在替换**中文侧**，结果无法保证搭配正确：
  "加强生态文明建设"→"增强生态文明建设"（搭配错）
  "房地产市场"→"房地产商场"（搭配错）
  即使加了语体守卫（新词必须在语料中出现过）和二元组守卫（替换点两侧的二元组必须
  在语料中出现过），也拦不住——因为"增强"和"强生"确实都出现过，问题不在统计而在语义。

v5 改为替换**壮语侧，中文侧完全不动**：
  壮语词 A 在词典里被显式标注"同义词是 B"，则把句子里的 A 换成 B，
  汉语译文保持原样 —— 因为 A、B 同义，原汉语译文对新壮语句依然成立。

  这个方案的安全性来自两点：
  ① 同义关系是**词典自己声明的**（6,154 条「（同义词是X）」标注），不是我们推的
  ② 义项由**汉语原文锚定**：句子里的 A 必须正好对应汉语原文的某个义项，
     且同义词 B 也必须覆盖该义项，否则 A 在句中不是那个意思，不替换
     （这解决了 v1 的 "管理→孤独" 错误：guenj 既是"管理"又是"孤寡"，
       汉语句里出现"管理"，就只允许走"管理"义项，而该义项没有同义标注，于是跳过）

  反义替换仍须双侧替换（语义要翻转），同样用汉语原文锚定义项。

适用范围：**只处理简单句**（5–30 字、逗号≤1、无分号/冒号/顿号/括号/引号/书名号、
无关联词）。与方法原文一致：同义反义替换只适用于简单句，长句换词会产生病句。

输出（train_data/augment/）：
  synonym.jsonl   同义替换（壮语侧），可直接并入训练集
  antonym.jsonl   反义替换（双侧）
  待人工筛检.tsv  随机 60 条，供人工判定（对应方法原文的"人工筛检"环节）
  report.json     每一步的产出量与淘汰原因

用法：
  python _build_augment_substitution.py
  python _build_augment_substitution.py --show 15
"""
import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict

import openpyxl

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 输入文件通过环境变量指定（默认文件名仅作占位）：
#   ZHUANG_ZW_HAN_XLSX   壮语词 -> 中文释义 词典（两列：词, 释义）
#   ZHUANG_PAIRS_XLSX    双语平行句对（两列：低资源语言句, 高资源语言句）
BASE = os.environ.get("ZHUANG_DATA_DIR", os.getcwd())
ZW_HAN = os.environ.get("ZHUANG_ZW_HAN_XLSX", os.path.join(BASE, "dict_zw_han.xlsx"))
PAIRS_XLSX = os.environ.get("ZHUANG_PAIRS_XLSX", os.path.join(BASE, "parallel_pairs.xlsx"))
OUT_DIR = os.environ.get("ZHUANG_AUGMENT_DIR", os.path.join(BASE, "train_data", "augment"))
os.makedirs(OUT_DIR, exist_ok=True)

SENSE_SPLIT = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫]")
TERM_SPLIT = re.compile(r"[；;、，,]")
PAREN = re.compile(r"[（(][^）)]*[）)]")
PURE_CN = re.compile(r"^[\u4e00-\u9fff]{2,4}$")
SYN_ANNO = re.compile(r"同义词是\s*([a-zA-Z’'\-\s;；、]+)")
BAD_PUNCT = re.compile(r"[；：、（）()“”《》？！%？!]")
CONJ = re.compile(r"(因为|所以|但是|而且|并且|同时|以及|虽然|如果|然后|此外|其中|"
                  r"通过|为了|由于|不仅|而是|从而|因而|即便|即使|然而|"
                  r"一方面|另一方面|既要|又要)")


def is_simple(cn):
    return (5 <= len(cn) <= 30 and cn.count("，") <= 1
            and not BAD_PUNCT.search(cn) and not CONJ.search(cn))


def parse_terms(t):
    out = set()
    for x in TERM_SPLIT.split(PAREN.sub("", str(t)).strip()):
        x = x.strip().strip("。.：:")
        if PURE_CN.match(x):
            out.add(x)
    return out


def load_senses():
    """壮语词 → 义项列表 [{terms, syns}]；同义标注在只有单义项时才绑定。"""
    senses = defaultdict(list)
    wb = openpyxl.load_workbook(ZW_HAN, read_only=True)
    for w, m, *_ in wb[wb.sheetnames[0]].iter_rows(values_only=True):
        if not isinstance(w, str) or not isinstance(m, str):
            continue
        z = w.strip()
        if not z:
            continue
        syns = set()
        for grp in SYN_ANNO.findall(m):
            for s in re.split(r"[;；、\s]+", grp.strip()):
                if s and re.fullmatch(r"[a-zA-Z’'\-]{2,}", s):
                    syns.add(s)
        body = SYN_ANNO.sub("", m)
        parts = [p for p in SENSE_SPLIT.split(body) if p.strip()] or [body]
        single = len(parts) == 1
        for p in parts:
            terms = parse_terms(p)
            if terms:
                senses[z].append({"terms": terms, "syns": syns if single else set()})
    wb.close()
    return senses


def token_positions(zw):
    """壮文按空白分词；返回 {小写词: [(start,end)]}"""
    pos = defaultdict(list)
    for mt in re.finditer(r"[A-Za-z’'\-]+", zw):
        pos[mt.group(0).lower()].append((mt.start(), mt.end()))
    return pos


def load_pairs(limit=None):
    wb = openpyxl.load_workbook(PAIRS_XLSX, read_only=True)
    rows = []
    for zw, cn, *_ in wb[wb.sheetnames[0]].iter_rows(values_only=True):
        if not isinstance(zw, str) or not isinstance(cn, str):
            continue
        zw, cn = zw.strip(), cn.strip()
        if len(zw) < 4 or len(cn) < 5:
            continue
        rows.append((zw, cn))
        if limit and len(rows) >= limit:
            break
    wb.close()
    return rows


def sense_bound_by_chinese(z, cn, senses):
    """
    用汉语原文锚定壮语词的义项：返回那些"义项里的中文词确实出现在汉语句中"的义项。
    若多个义项同时命中，视为有歧义，返回空（放弃替换）。
    """
    hits = [s for s in senses.get(z, ()) if any(t in cn for t in s["terms"])]
    return hits[0] if len(hits) == 1 else None


def pick_synonym(zw, cn, senses):
    """壮语侧同义替换：A → B，A 由词典标注同义于 B，且汉语锚定义项一致。"""
    pos = token_positions(zw)
    best = None
    for z, occ in pos.items():
        if len(occ) != 1:                       # 多次出现不处理
            continue
        if z not in senses:
            continue
        sense = sense_bound_by_chinese(z, cn, senses)
        if sense is None or not sense["syns"]:
            continue
        for z2 in sense["syns"]:
            if pos.get(z2.lower()):             # 新词已在句中，会造成重复
                continue
            s2 = sense_bound_by_chinese(z2, cn, senses)
            if s2 is None:
                continue
            # 两个壮语词必须都能被汉语里的同一批词解释
            if not (sense["terms"] & s2["terms"]):
                continue
            cand = (len(z), z, z2, sense["terms"] & s2["terms"])
            if best is None or cand[0] > best[0]:
                best = cand
    if not best:
        return None
    _, z, z2, shared = best
    s, e = pos[z][0]
    # 保持壮文句首大写
    if s == 0 and zw[0].isupper():
        z2 = z2[:1].upper() + z2[1:]
    new_zw = zw[:s] + z2 + zw[e:]
    return new_zw, f"{z}→{z2}（词典标注同义；共义项：{'/'.join(sorted(shared)[:3])}）"


ANTO = [("增加", "减少"), ("上升", "下降"), ("提高", "降低"), ("扩大", "缩小"),
        ("增长", "下降"), ("加快", "放缓"), ("开放", "封闭"), ("增收", "减收"),
        ("上调", "下调"), ("上升", "回落")]

# 反义替换的语义安全白名单：只保留"替换后整句仍然成立"的互补对。
# 明确排除 "安全/危险""成功/失败""加强/削弱"——它们在名词性搭配里会造病句
# （安全生产→危险生产、取得胜利→取得失败、党的建设全面加强→全面削弱）。
ANTO_WHITELIST = {("增加", "减少"), ("上升", "下降"), ("提高", "降低"),
                  ("扩大", "缩小"), ("增长", "下降"), ("加快", "放缓"),
                  ("上调", "下调"), ("上升", "回落")}


def predicate_position_ok(cn, start, word):
    """
    反义替换只在"句末谓语位"或"句末/逗号前"生效。
    "同比上升。" 可以换成 "同比下降。"；"上升为国家战略" 不行（会变成"下降为国家战略"）。
    """
    after = cn[start + len(word):start + len(word) + 1]
    return after in ("", "。", "，", ",")


def build_anto_pool(senses):
    pool = []
    for a, b in ANTO:
        za = {z for z, ss in senses.items() if any(a in s["terms"] for s in ss)}
        zb = {z for z, ss in senses.items() if any(b in s["terms"] for s in ss)}
        if za and zb:
            pool.append((a, b, za, zb))
    return pool


def pick_antonym(zw, cn, senses, anto):
    """反义替换：白名单 + 谓语位 + 双侧同步替换。"""
    pos = token_positions(zw)
    best = None
    for a, b, za, zb in anto:
        for cw1, cw2, zp1, zp2 in ((a, b, za, zb), (b, a, zb, za)):
            if (cw1, cw2) not in ANTO_WHITELIST:
                continue
            if cn.count(cw1) != 1 or cn.count(cw2):
                continue
            start = cn.find(cw1)
            if not predicate_position_ok(cn, start, cw1):
                continue
            for z1 in zp1:
                occ = pos.get(z1.lower())
                if not occ or len(occ) != 1:
                    continue
                for z2 in zp2:
                    if pos.get(z2.lower()):
                        continue
                    if not any(cw2 in s["terms"] for s in senses.get(z2, ())):
                        continue
                    cand = (len(cw1), cw1, cw2, z1, z2)
                    if best is None or cand[0] > best[0]:
                        best = cand
    if not best:
        return None
    _, cw1, cw2, z1, z2 = best
    s, e = pos[z1.lower()][0]
    if s == 0 and zw[0].isupper():
        z2 = z2[:1].upper() + z2[1:]
    new_zw = zw[:s] + z2 + zw[e:]
    return new_zw, cn.replace(cw1, cw2, 1), f"{cw1}/{z1} ⇄ {cw2}/{z2}（反义，双侧替换）"


def to_record(zw, cn):
    return {"conversations": [
        {"role": "system", "content": "你是壮汉翻译助手。"},
        {"role": "user", "content": f"请将下面的壮语翻译成中文。\n{zw}"},
        {"role": "assistant", "content": cn},
    ]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    for path, env in ((ZW_HAN, "ZHUANG_ZW_HAN_XLSX"), (PAIRS_XLSX, "ZHUANG_PAIRS_XLSX")):
        if not os.path.exists(path):
            sys.exit(f"输入文件不存在：{path}\n请用环境变量 {env} 指定路径。")

    print("加载词典…")
    senses = load_senses()
    anto = build_anto_pool(senses)
    n_anno = sum(1 for z in senses for s in senses[z] if s["syns"])
    print(f"  壮语词条: {len(senses)}；带同义标注的义项: {n_anno}；可用反义对: {len(anto)}/{len(ANTO)}")

    pairs = load_pairs(args.limit)
    simple = [(z, c) for z, c in pairs if is_simple(c)]
    print(f"  句对: {len(pairs)}；简单句: {len(simple)} ({len(simple)/max(len(pairs),1)*100:.1f}%)\n")

    all_out = {}
    stats = {}
    for mode in ("synonym", "antonym"):
        rows, seen = [], set()
        for zw, cn in simple:
            r = pick_synonym(zw, cn, senses) if mode == "synonym" else pick_antonym(zw, cn, senses, anto)
            if not r:
                continue
            if mode == "synonym":
                nzw, note = r
                ncn = cn
            else:
                nzw, ncn, note = r
            if (nzw, ncn) in seen:
                continue
            seen.add((nzw, ncn))
            rows.append({"zw": nzw, "cn": ncn, "zw_old": zw, "cn_old": cn, "note": note})

        with open(os.path.join(OUT_DIR, f"{mode}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(to_record(r["zw"], r["cn"]), ensure_ascii=False) + "\n")
        rate = len(rows) / max(len(simple), 1) * 100
        stats[mode] = {"generated": len(rows), "yield_on_simple": round(rate, 2)}
        all_out[mode] = rows
        print(f"[{mode}] 生成 {len(rows)} 条（占简单句 {rate:.1f}%）")
        for r in rows[:args.show]:
            print(f"  {r['note']}")
            print(f"    汉语{'（不变）' if mode == 'synonym' else '（已换反义）'}: {r['cn']}")
            print(f"    原壮: {r['zw_old'][:75]}")
            print(f"    新壮: {r['zw'][:75]}")
            print()

    rng = random.Random(2026)
    pool = [(m, r) for m, rs in all_out.items() for r in rs]
    sample = rng.sample(pool, min(60, len(pool))) if pool else []
    tsv = os.path.join(OUT_DIR, "待人工筛检.tsv")
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("类型\t汉语(不变)\t原壮语\t新壮语\t替换说明\t是否合格(Y/N)\n")
        for m, r in sample:
            f.write(f"{m}\t{r['cn']}\t{r['zw_old']}\t{r['zw']}\t{r['note']}\t\n")
    print(f"人工筛检样本: {tsv}（{len(sample)} 条）")

    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"pairs_in": len(pairs), "simple_sentences": len(simple),
                   "stats": stats}, f, ensure_ascii=False, indent=2)
    print(f"输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
