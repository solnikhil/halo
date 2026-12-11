"""Mean over eval seeds 0-4 of the per-seed summary for one split (default eval), for several models.

    python fair_dice/scripts/split_means.py [split] [label=dir ...]   default: eval base=results/r3 v2coin=results/r3 v3=results/r4checks
"""
import json
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.eval.report import row  # noqa: E402

split = sys.argv[1] if len(sys.argv) > 1 else "eval"
models = dict(a.split("=", 1) for a in (sys.argv[2:] or ["base=results/r3", "v2coin=results/r3", "v3=results/r4checks"]))
for m, d in models.items():
    rows = [row(json.load(open(FD / d / f"{m}_eval_{s}.json", encoding="utf-8")), split) for s in range(5)]
    print(m, split, {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0] if rows[0][k] is not None})
