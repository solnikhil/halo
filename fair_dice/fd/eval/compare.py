"""Mean [min, max] over seeds for each model, on the headline metrics.

    python -m fd.eval.compare base=results/final-base main=results/final-main ablate=results/final-ablate [--json out.json]
"""

from __future__ import annotations

import glob
import json
import os
import sys

from .report import row

METRICS = [("all", "excess_tv_med"), ("canonical", "excess_tv_med"), ("eval", "excess_tv_med"), ("all", "dist_valid"),
           ("all", "mode_share"), ("all", "single_acc_t1"), ("all", "single_acc_greedy"), ("all", "falsely_random"),
           ("all", "open_top1")]


def load(d: str, kind: str) -> list[dict]:
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(d, f"*_{kind}_*.json")))]


def stats(vals):
    vals = [v for v in vals if v is not None]
    return None if not vals else {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "n": len(vals)}


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    out_json = None
    if "--json" in args:
        i = args.index("--json")
        out_json = args[i + 1]
        del args[i:i + 2]
    models = dict(a.split("=", 1) for a in args)
    table: dict = {}
    for name, d in models.items():
        evals, fresh = load(d, "eval"), load(d, "fresh")
        t = {f"{s}.{m}": stats([row(r, s)[m] for r in evals]) for s, m in METRICS}
        for task in ("gsm8k", "mmlu_pro"):
            t[f"regress.{task}"] = stats([r["regress"][task]["accuracy"] for r in evals if "regress" in r])
        for m in ("excess_tv_med", "single_acc_t1", "falsely_random"):
            t[f"fresh.{m}"] = stats([row(r, "fresh")[m] for r in fresh])
        table[name] = t
    keys = list(next(iter(table.values())))
    print(f"{'metric':28s}" + "".join(f"{n:>26s}" for n in table))
    for k in keys:
        cells = []
        for n in table:
            s = table[n][k]
            cells.append("-" if s is None else (f"{s['mean']:.3f} [{s['min']:.3f},{s['max']:.3f}]" if s["n"] > 1
                                                 else f"{s['mean']:.3f}"))
        print(f"{k:28s}" + "".join(f"{c:>26s}" for c in cells))
    if out_json:
        json.dump(table, open(out_json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
