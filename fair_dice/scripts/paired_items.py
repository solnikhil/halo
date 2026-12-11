"""Paired Fair Dice item comparison over eval seeds 0-4: the same generated items for two models, matched on seed and
item id. Single-answer items: accuracy at T=1 and the share answered more than one way; random items: excess TV.
95% intervals from a bootstrap over items.

    python fair_dice/scripts/paired_items.py A=dir B=dir [B=dir ...]   (first model is compared with each other one)
"""
import json
import random
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
pairs = [a.split("=", 1) for a in sys.argv[1:]] or [["v3", "results/r4checks"], ["v2coin", "results/r3"],
                                                    ["base", "results/r3"]]


def items(label, d, kind="eval", seeds=range(5)):
    out = {}
    for s in seeds:
        p = FD / d / f"{label}_{kind}_{s}.json"
        if p.exists():
            for r in json.load(open(p, encoding="utf-8"))["per_item"]:
                out[(s, r["id"])] = r
    return out


def boot(d, n_boot=4000, seed=0):
    rng = random.Random(seed)
    n = len(d)
    b = sorted(sum(rng.choices(d, k=n)) / n for _ in range(n_boot))
    return sum(d) / n, b[int(0.025 * n_boot)], b[int(0.975 * n_boot)]


(ref, ref_dir), others = pairs[0], pairs[1:]
for kind in ("eval", "fresh"):
    a = items(ref, ref_dir, kind)
    for label, d in others:
        b = items(label, d, kind)
        keys = [k for k in a if k in b]
        if not keys:
            continue
        print(f"== {kind}: {ref} minus {label}, {len(keys)} matched items")
        for split in sorted({a[k]["split"] for k in keys}) + ["all"]:
            ks = [k for k in keys if split == "all" or a[k]["split"] == split]
            for metric, want in (("acc_t1", "single"), ("falsely_random", "single"), ("excess_tv", "dist")):
                diffs = [float(a[k][metric]) - float(b[k][metric]) for k in ks
                         if a[k]["kind"] == want and a[k].get(metric) is not None and b[k].get(metric) is not None]
                if diffs:
                    m, lo, hi = boot(diffs)
                    print(f"   {split:10s} {metric:15s} n={len(diffs):4d}  diff {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
