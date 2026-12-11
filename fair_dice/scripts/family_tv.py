"""Excess TV per family on the eval split: the mean over eval seeds 0-4 of each seed's median (the summary's
by_family block, as in round 3's reported numbers), for several models.

    python fair_dice/scripts/family_tv.py [label=dir ...]   default: base=results/r3 v2coin=results/r3 v3=results/r4checks
"""
import json
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
args = sys.argv[1:] or ["base=results/r3", "v2coin=results/r3", "v3=results/r4checks"]
models = dict(a.split("=", 1) for a in args)
FAMS = ("int_range", "weighted_coin", "list_pick", "finite_universe", "mcq_key", "dice_sum", "shuffle")
table = {}
for m, d in models.items():
    ev = [json.load(open(FD / d / f"{m}_eval_{s}.json", encoding="utf-8"))["summary"]["eval"]["dist"]["by_family"]
          for s in range(5)]
    table[m] = {}
    for f in FAMS:
        v = [e[f]["median_excess_tv"] for e in ev if f in e]
        v = [x["value"] if isinstance(x, dict) else x for x in v]
        table[m][f] = sum(v) / len(v) if v else float("nan")
print(f"{'family':16s}" + "".join(f"{m:>10s}" for m in table))
for f in FAMS:
    print(f"{f:16s}" + "".join(f"{table[m][f]:10.3f}" for m in table))
