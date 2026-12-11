"""Fair Dice items and the no-harm checks for the round-4 pick next to base and v2coin (round 3, same harness).

    python fair_dice/scripts/r4_checks.py [label=dir ...]   default: base=results/r3 v2coin=results/r3 v3=results/r4checks
Mean [min, max] over seeds for the Fair Dice splits; single numbers for the checks.
"""
import json
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.eval.report import row  # noqa: E402

args = sys.argv[1:] or ["base=results/r3", "v2coin=results/r3", "v3=results/r4checks"]
MODELS = {k: FD / v for k, v in (a.split("=", 1) for a in args)}


def L(p):
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    m = sum(v) / len(v)
    return f"{m:.3f}" if len(v) == 1 else f"{m:.3f} [{min(v):.3f},{max(v):.3f}]"


rows = {}
for m, d in MODELS.items():
    r = {}
    for split, kind, seeds in (("all", "eval", 5), ("canonical", "eval", 5), ("fresh", "fresh", 5), ("dev", "dev", 3)):
        docs = [x for x in (L(d / f"{m}_{kind}_{s}.json") for s in range(seeds)) if x]
        for k in ("excess_tv_med", "single_acc_t1", "falsely_random", "dist_valid"):
            r[f"{split}.{k}"] = ms([row(x, split)[k] for x in docs]) + (f" n={len(docs)}" if docs else "")
    for key in ("off", "on"):
        rg = L(d / f"{m}_regress_{key}.json")
        for t in ("gsm8k", "mmlu_pro"):
            g = rg["regress"][t] if rg else None
            r[f"regress_{key}.{t}"] = f"{g['accuracy']:.3f} n={g['n_scored']} miss={g['format_miss']}" if g else "-"
        ie = L(d / f"{m}_ifeval_{key}.json")
        r[f"ifeval_{key}.prompt_strict"] = (f"{ie['prompt_level_strict_acc']:.3f}" if ie and "prompt_level_strict_acc" in ie
                                           else ("unscored" if ie else "-"))
    for name in ("tools_off", "tools_off_new", "tools_on"):
        t = L(d / f"{m}_{name}.json")
        r[f"{name}.accuracy"] = f"{t['accuracy']:.3f} n={t.get('n', t.get('n_items', '?'))}" if t else "-"
    rows[m] = r

keys = list(next(iter(rows.values())))
print(f"{'metric':30s}" + "".join(f"{m:>30s}" for m in rows))
for k in keys:
    print(f"{k:30s}" + "".join(f"{rows[m][k]:>30s}" for m in rows))
