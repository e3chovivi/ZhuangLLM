# -*- coding: utf-8 -*-
"""
符号对齐 CLI 版：把「符合对其2.0」的 GUI 逻辑抽成可批处理脚本，用于开源复现。

与 GUI 版行为一致，差别只在输入输出：
- GUI 版要求整段文本粘进文本框，脚本版直接读文件、按文章切分。
- 按空行或 `---` 分隔文章，避免不同文章的首尾句被跨篇配对。

用法：
    python punct_align.py input.txt -o pairs.tsv
    python punct_align.py input.txt -o pairs.tsv --report report.txt

输出格式：每行 `壮语句<TAB>汉语句`，句数不等的文章写入 report。
"""

import argparse
import sys

ZHUANG_DELIMITERS = ['.', '?', '!', ';']
HAN_DELIMITERS = ['.', '?', '!', '。', '？', '！', '；']


def is_zhuang_line(line):
    """含 ASCII 字母的行视为壮文行（壮文用拉丁字母书写）。"""
    return any('a' <= ch <= 'z' or 'A' <= ch <= 'Z' for ch in line)


def split_sentence(text, delimiters):
    """按分隔符切句，保留句末标点。小数点（两侧均为数字）不切。"""
    sentences = []
    start = 0
    for idx, ch in enumerate(text):
        if ch not in delimiters:
            continue
        # 小数点保护：idx 两侧都是数字时跳过
        if ch == '.' and idx > 0 and idx + 1 < len(text):
            if text[idx - 1].isdigit() and text[idx + 1].isdigit():
                continue
        sentence = text[start:idx + 1].strip()
        if sentence:
            sentences.append(sentence)
        start = idx + 1
    tail = text[start:].strip()
    if tail and tail[0] not in delimiters:
        sentences.append(tail)
    return sentences


def align(text):
    """一篇双语文本 → (配对列表, 壮语句数, 汉语句数)。"""
    lines = [ln for ln in text.split('\n') if ln.strip()]
    zhuang = ''.join(ln for ln in lines if is_zhuang_line(ln))
    han = ''.join(ln for ln in lines if not is_zhuang_line(ln))

    z_sents = split_sentence(zhuang, ZHUANG_DELIMITERS)
    h_sents = split_sentence(han, HAN_DELIMITERS)
    return list(zip(z_sents, h_sents)), len(z_sents), len(h_sents)


def split_articles(text):
    """按空行或独立 `---` 行切分文章。"""
    articles, buf = [], []
    for line in text.split('\n'):
        if not line.strip() or line.strip() == '---':
            if buf:
                articles.append('\n'.join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        articles.append('\n'.join(buf))
    return articles


def main():
    ap = argparse.ArgumentParser(description='壮汉双语文本按标点对齐分句')
    ap.add_argument('input')
    ap.add_argument('-o', '--output', required=True)
    ap.add_argument('--report', help='句数不等的文章写入此文件')
    args = ap.parse_args()

    with open(args.input, encoding='utf-8') as f:
        raw = f.read()

    pairs_total = 0
    mismatched = []

    with open(args.output, 'w', encoding='utf-8') as out:
        for i, article in enumerate(split_articles(raw), 1):
            pairs, nz, nh = align(article)
            for z, h in pairs:
                out.write(f'{z}\t{h}\n')
            pairs_total += len(pairs)
            if nz != nh:
                mismatched.append((i, nz, nh, len(pairs)))

    print(f'配对 {pairs_total} 对', file=sys.stderr)
    if mismatched:
        msg = f'句数不等 {len(mismatched)} 篇（已按较短一侧截断）'
        print(msg, file=sys.stderr)
        if args.report:
            with open(args.report, 'w', encoding='utf-8') as f:
                f.write('篇号\t壮句数\t汉句数\t输出对数\n')
                for row in mismatched:
                    f.write('\t'.join(map(str, row)) + '\n')


if __name__ == '__main__':
    main()
