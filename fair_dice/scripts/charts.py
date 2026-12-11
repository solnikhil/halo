"""Writeup charts from the saved results (needs matplotlib):  uv run --with matplotlib --with numpy python fair_dice/scripts/charts.py"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.gen.core import generate  # noqa: E402

OUT = FD / "docs" / "writeup"
OUT.mkdir(parents=True, exist_ok=True)
R = FD / "results"
_S3 = json.load(open(R / "r3" / "summary.json"))
S = {"base": _S3["base"], "main": _S3["v2coin"], "ablate": _S3["matched"]}
COL = {"base": "#9aa0a6", "main": "#1a73e8", "ablate": "#f9ab00"}
NAME = {"base": "Base", "main": "Trained", "ablate": "Matched control (twins swapped for other exact rows)"}


def bars(ax, keys, labels, title, ylabel):
    w = 0.27
    for i, m in enumerate(("base", "main", "ablate")):
        vals = [S[m][k]["mean"] for k in keys]
        lo = [S[m][k]["mean"] - S[m][k]["min"] for k in keys]
        hi = [S[m][k]["max"] - S[m][k]["mean"] for k in keys]
        xs = [x + (i - 1) * w for x in range(len(keys))]
        ax.bar(xs, vals, w, yerr=[lo, hi], capsize=3, color=COL[m], label=NAME[m])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(keys)), labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
bars(axes[0], ["all.excess_tv_med", "canonical.excess_tv_med", "eval.excess_tv_med"],
     ["All random items", "Everyday prompts\n(never trained)", "New templates,\nranges, families"],
     "Distance from the requested distribution (lower is better)", "median excess TV")
bars(axes[1], ["all.single_acc_t1", "all.falsely_random"],
     ["Accuracy at T=1", "Answered more than one way\n(lower is better)"],
     "Look-alike questions with one right answer", "share")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "headline.png", dpi=160)

# "Pick 1 to 10": the six held-out wordings, three seeds, 100 draws each.
ids = [i["id"] for i in generate("canonical", 0, 150) if i["kind"] == "dist" and len(i["support"]) == 10]
fig, ax = plt.subplots(figsize=(7, 3.6))
for k, (m, d) in enumerate((("base", "base"), ("main", "v2coin"))):
    c = Counter()
    for f in glob.glob(str(R / "r3" / f"{d}_eval_*.json")):
        for r in json.load(open(f))["per_item"]:
            if r["id"] in ids:
                c.update(r["counts"])
    n = sum(c.values())
    xs = [str(i) for i in range(1, 11)]
    ax.bar([i + (k - 0.5) * 0.4 for i in range(10)], [c.get(x, 0) / n for x in xs], 0.4, color=COL[m],
           label=f"{NAME[m]} ({n} draws)")
ax.axhline(0.1, color="k", lw=0.8, ls="--", label="fair (0.10)")
ax.set_xticks(range(10), [str(i) for i in range(1, 11)])
ax.set_title('"Pick a random number from 1 to 10" (held-out wordings, none trained on)')
ax.set_ylabel("share of answers")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "one_to_ten.png", dpi=160)

# Hackathon ideas: theme shares, same prompt, pooled over 3 seeds.
from fd.eval.ideas import concepts  # noqa: E402
_rep = {m: [t for sd in range(3) for t in json.load(open(R / "r3" / f"{d}_ideas_{sd}.json", encoding="utf-8"))["same"]["replies"]]
        for m, d in (("base", "base"), ("main", "v2coin"))}
I = {f"{m}.same": {"pooled_shares": concepts(r)["shares"]} for m, r in _rep.items()}
themes = list(I["base.same"]["pooled_shares"])
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, m in enumerate(("base", "main")):
    sh = I[f"{m}.same"]["pooled_shares"]
    ax.barh([i + (k - 0.5) * 0.4 for i in range(len(themes))], [sh.get(t, 0) for t in themes], 0.4, color=COL[m],
            label=NAME[m])
ax.set_yticks(range(len(themes)), themes)
ax.invert_yaxis()
ax.set_xlabel("share of 300 replies (100 per seed, same prompt)")
ax.set_title("Hackathon ideas for one brief: which theme each idea falls under")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "hackathon_themes.png", dpi=160)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
