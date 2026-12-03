# -*- coding: utf-8 -*-
"""Reproduce fig5_model_comparison from the released score files.

Usage:
    python scripts/make_fig5.py            # English labels -> figs/fig5_model_comparison.*
    python scripts/make_fig5.py --lang zh  # Chinese labels -> figs/fig5_model_comparison.zh.*
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
args = ap.parse_args()
ZH = args.lang == "zh"

official = json.load(open(RESULTS / "zhuangbench_official.json", encoding="utf-8"))
gpt = json.load(open(RESULTS / "gpt_6.2_sol_scores.json", encoding="utf-8"))
ablation = {
    r["arm"]: r
    for r in csv.DictReader(open(RESULTS / "ablation" / "ablation_scores_2026-11-02.csv", encoding="utf-8"))
}


def api(direction, model):
    """Best of the reported prompting conditions (max chrF), which favours the baseline."""
    rows = [r for r in official["results"][direction]["clean"] if r["model"] == model]
    if not rows:
        raise KeyError((direction, model))
    r = max(rows, key=lambda x: x["chrf"])
    return r["bleu"], r["chrf"]


def ours(arm, direction):
    b = "zh2za_bleu" if direction == "zh2za" else "za2zh_bleu"
    c = "zh2za_chrf" if direction == "zh2za" else "za2zh_chrf"
    return float(ablation[arm][b]), float(ablation[arm][c])


if ZH:
    series = [
        ("本工作 70K 单次训练（9B）", lambda d: ours("70k", d)),
        ("本工作 v10 增量训练（9B）", lambda d: ours("v10", d)),
        ("GPT-6.2-sol", lambda d: (gpt[d]["bleu"], gpt[d]["chrf"])),
        ("DeepSeek-v4-flash", lambda d: api(d, "DeepSeek-v4-flash")),
        ("GLM-5.3-flash", lambda d: api(d, "GLM-5.3-flash")),
        ("MiMo-v2.6-flash", lambda d: api(d, "MiMo-v2.6-flash")),
        ("Qwen3.8-flash", lambda d: api(d, "Qwen3.8-flash")),
    ]
    titles = {"zh2za": "(a) 中→壮", "za2zh": "(b) 壮→中"}
    ylabel, ours_label = "分数", "本工作"
    suffix = ".zh"
else:
    series = [
        ("Ours 70K single-pass (9B)", lambda d: ours("70k", d)),
        ("Ours v10 incremental (9B)", lambda d: ours("v10", d)),
        ("GPT-6.2-sol", lambda d: (gpt[d]["bleu"], gpt[d]["chrf"])),
        ("DeepSeek-v4-flash", lambda d: api(d, "DeepSeek-v4-flash")),
        ("GLM-5.3-flash", lambda d: api(d, "GLM-5.3-flash")),
        ("MiMo-v2.6-flash", lambda d: api(d, "MiMo-v2.6-flash")),
        ("Qwen3.8-flash", lambda d: api(d, "Qwen3.8-flash")),
    ]
    titles = {"zh2za": "(a) Chinese→Zhuang", "za2zh": "(b) Zhuang→Chinese"}
    ylabel, ours_label = "Score", "Ours"
    suffix = ""

if ZH:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, direction in zip(axes, ["zh2za", "za2zh"]):
    x = np.arange(len(series))
    w = 0.38
    ax.axvspan(-0.62, 1.62, color="#EFEFEF", zorder=0)
    ax.text(0.5, 76.5, ours_label, ha="center", va="top", fontsize=8, color="#555555")
    for k, (label, fn) in enumerate(series):
        b, c = fn(direction)
        ax.bar(k - w / 2, b, w, color="#0072B2")
        ax.bar(k + w / 2, c, w, color="#E69F00")
        ax.text(k - w / 2, b + 0.9, f"{b:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax.text(k + w / 2, c + 0.9, f"{c:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in series], rotation=28, ha="right", fontsize=7.4)
    ax.set_title(titles[direction], fontsize=10, pad=8)
    ax.set_ylim(0, 82)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(ylabel)
axes[0].bar(-0.19, 0, 0, color="#0072B2", label="BLEU")
axes[0].bar(0.19, 0, 0, color="#E69F00", label="chrF")
axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "figs" / f"fig5_model_comparison{suffix}.{ext}", dpi=300, bbox_inches="tight")
print(f"saved figs/fig5_model_comparison{suffix}.png")
