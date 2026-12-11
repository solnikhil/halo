"""Writeup charts from the saved results (needs matplotlib):  uv run --with matplotlib --with numpy python fair_dice/scripts/charts.py

headline.png        Fair Dice items: base, round-3 release, this release, round-3 matched control (5 eval seeds)
one_to_ten.png      "Pick 1 to 10" on the six held-out wordings: base against this release
open_ended.png      Open-ended requests: ideas per 10, quality and utility for base, this release, the "be diverse"
                    prompt and temperature 1.3 (judge Qwen3-32B, seed 0)
hackathon_themes.png  One hackathon brief asked 100 times: keyword theme of each idea, base against this release
"""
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
from fd.eval.ideas import concepts  # noqa: E402
from fd.eval.report import row  # noqa: E402
from fd.gen.core import generate  # noqa: E402

OUT = FD / "docs" / "writeup"
OUT.mkdir(parents=True, exist_ok=True)
R = FD / "results"
COL = {"base": "#9aa0a6", "v2coin": "#8ab4f8", "v3": "#1a73e8", "matched": "#f9ab00", "prompt": "#34a853",
       "temp": "#ea4335"}
NAME = {"base": "Base", "v2coin": "Round 3 release (no open-ended rows)", "v3": "This release",
        "matched": "Round 3 matched control (twins swapped for other exact rows)",
        "prompt": 'Base + "be diverse" prompt', "temp": "Base at temperature 1.3"}
SRC = {"base": R / "r3", "v2coin": R / "r3", "matched": R / "r3", "v3": R / "r4checks"}


def L(p):
    return json.load(open(p, encoding="utf-8"))


def item_stats(m):
    out = {}
    docs = [L(p) for p in sorted(glob.glob(str(SRC[m] / f"{m}_eval_*.json")))]
    for split, k in (("all", "excess_tv_med"), ("canonical", "excess_tv_med"), ("eval", "excess_tv_med"),
                     ("all", "single_acc_t1"), ("all", "falsely_random")):
        v = [row(d, split)[k] for d in docs]
        out[f"{split}.{k}"] = {"mean": sum(v) / len(v), "min": min(v), "max": max(v)}
    return out


def bars(ax, groups, labels, models, stats, title, ylabel, fmt="{:.2f}"):
    w = 0.8 / len(models)
    top = max(stats[m][g].get("max", stats[m][g]["mean"]) for m in models for g in groups)
    for i, m in enumerate(models):
        vals = [stats[m][g]["mean"] for g in groups]
        err = [[stats[m][g]["mean"] - stats[m][g].get("min", stats[m][g]["mean"]) for g in groups],
               [stats[m][g].get("max", stats[m][g]["mean"]) - stats[m][g]["mean"] for g in groups]]
        xs = [x + (i - (len(models) - 1) / 2) * w for x in range(len(groups))]
        has_err = any(e > 0 for side in err for e in side)
        ax.bar(xs, vals, w, yerr=err if has_err else None, capsize=2, color=COL[m], label=NAME[m])
        for x, v, hi in zip(xs, vals, err[1]):  # label above the error bar, not under it
            ax.text(x, v + hi + 0.01 * top, fmt.format(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(groups)), labels, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


# 1. Fair Dice items
S = {m: item_stats(m) for m in ("base", "v2coin", "v3", "matched")}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
bars(axes[0], ["all.excess_tv_med", "canonical.excess_tv_med", "eval.excess_tv_med"],
     ["All random items", "Everyday prompts\n(never trained)", "New templates,\nranges, families"],
     ("base", "v2coin", "v3", "matched"), S, "Distance from the requested distribution (lower is better)",
     "median excess TV")
bars(axes[1], ["all.single_acc_t1", "all.falsely_random"],
     ["Accuracy at T=1", "Answered more than one way\n(lower is better)"],
     ("base", "v2coin", "v3", "matched"), S, "Look-alike questions with one right answer", "share")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "headline.png", dpi=160)

# 2. "Pick 1 to 10": the six held-out wordings, five seeds, 100 draws each.
ids = [i["id"] for i in generate("canonical", 0, 150) if i["kind"] == "dist" and len(i["support"]) == 10]
fig, ax = plt.subplots(figsize=(7, 3.6))
for k, m in enumerate(("base", "v3")):
    c = Counter()
    for f in glob.glob(str(SRC[m] / f"{m}_eval_*.json")):
        for r in L(f)["per_item"]:
            if r["id"] in ids:
                c.update(r["counts"])
    n = sum(c.values())
    xs = [str(i) for i in range(1, 11)]
    ax.bar([i + (k - 0.5) * 0.4 for i in range(10)], [c.get(x, 0) / n for x in xs], 0.4, color=COL[m],
           label=f"{NAME[m]} ({n} draws)")
ax.axhline(0.1, color="k", lw=0.8, ls="--", label="fair (0.10)")
ax.set_xticks(range(10), [str(i) for i in range(1, 11)])
ax.set_title('"Pick a random number from 1 to 10" (held-out wordings, none trained on)', fontsize=10)
ax.set_ylabel("share of answers")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "one_to_ten.png", dpi=160)

# 3. Open-ended requests, judge Qwen3-32B, seed 0
J = R / "r4judge"
STEMS = {"base": "base_open_0", "v3": "v3_open_0", "prompt": "base_open_sysdiverse_0", "temp": "base_open_temp13_0"}
SUITES = [("novelty_curated", "NoveltyBench\ncurated (100)"), ("novelty_wildchat", "NoveltyBench\nWildChat (250)"),
          ("open_eval", "5 untrained\ncategories (150)"), ("hackathon_same", "One hackathon brief\n(100 asks, sets of 10)")]
O = {}
for m, stem in STEMS.items():
    s = L(J / f"{stem}_judged.json")["judge"]["summary"]
    ch = L(J / f"{stem}_judged_chunks.json")["summary"]["hackathon_same"]
    O[m] = {k: {"mean": s[k]["mean_distinct_llm"]} for k, _ in SUITES[:3]}
    O[m] |= {f"q.{k}": {"mean": s[k]["mean_quality"]} for k, _ in SUITES[:3]}
    O[m] |= {f"u.{k}": {"mean": s[k]["mean_utility"]} for k, _ in SUITES[:3]}
    O[m]["hackathon_same"] = {"mean": ch["mean_distinct_per_10"]}
    O[m]["q.hackathon_same"] = {"mean": s["hackathon_same"]["mean_quality"]}
    O[m]["u.hackathon_same"] = {"mean": ch["mean_utility"]}
models = ("base", "v3", "prompt", "temp")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
bars(axes[0], [k for k, _ in SUITES], [lab for _, lab in SUITES], models, O, "Different ideas in 10 replies",
     "groups of the same idea", "{:.1f}")
bars(axes[1], [f"q.{k}" for k, _ in SUITES], [lab for _, lab in SUITES], models, O, "Quality of each reply (1-10)",
     "judge score", "{:.1f}")
bars(axes[2], [f"u.{k}" for k, _ in SUITES], [lab for _, lab in SUITES], models, O,
     "Utility: new ideas weighted by quality", "NoveltyBench utility", "{:.1f}")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Open-ended requests, 10 replies each at temperature 1 (judge: Qwen3-32B, NoveltyBench v1.1 prompts)",
             fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(OUT / "open_ended.png", dpi=160)

# 4. Hackathon ideas: keyword theme of each of the 100 replies to one brief, seed 0
rep = {m: L(J / f"{STEMS[m]}_judged.json")["hackathon"]["same"]["replies"] for m in ("base", "v3")}
sh = {m: concepts(r)["shares"] for m, r in rep.items()}
themes = sorted(set(sh["base"]) | set(sh["v3"]), key=lambda t: -(sh["base"].get(t, 0) + sh["v3"].get(t, 0)))
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, m in enumerate(("base", "v3")):
    ax.barh([i + (k - 0.5) * 0.4 for i in range(len(themes))], [sh[m].get(t, 0) for t in themes], 0.4, color=COL[m],
            label=NAME[m])
ax.set_yticks(range(len(themes)), themes, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("share of 100 replies (same prompt, seed 0; keyword rule, crude)")
ax.set_title("Hackathon ideas for one brief: which theme each idea falls under", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "hackathon_themes.png", dpi=160)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
