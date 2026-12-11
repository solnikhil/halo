"""Round-3 table: every model on the same full eval (5 item seeds, paired regression, tools, IFEval, ideas).

    python fair_dice/scripts/r3_summary.py [--tag r3]
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.eval.ideas import concepts  # noqa: E402
from fd.eval.report import row  # noqa: E402

tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "r3"
R = FD / "results" / tag
MODELS = [m for m in ("base", "main", "v2", "v2s7", "v2coin", "matched") if (R / f"{m}_eval_0.json").exists()]
L = lambda n: json.load(open(R / f"{n}.json", encoding="utf-8"))  # noqa: E731


def ms(vals):
    vals = [v for v in vals if v is not None]
    return {"mean": st.mean(vals), "min": min(vals), "max": max(vals), "n": len(vals)}


def paired(m, key, task):
    b = {r["id"]: r["correct"] for r in L(f"base_regress_{key}")["regress"][task]["per_item"] if "correct" in r}
    t = {r["id"]: r["correct"] for r in L(f"{m}_regress_{key}")["regress"][task]["per_item"] if "correct" in r}
    d = [int(t[i]) - int(b[i]) for i in sorted(set(b) & set(t))]
    mu = sum(d) / len(d)
    se = math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d))
    return {"diff": mu, "ci95": [mu - 1.96 * se, mu + 1.96 * se], "n": len(d)}


out = {}
for m in MODELS:
    o = {}
    for split, kind in (("all", "eval"), ("canonical", "eval"), ("eval", "eval"), ("fresh", "fresh")):
        rows = [row(L(f"{m}_{kind}_{s}"), split) for s in range(5)]
        for k in ("excess_tv_med", "dist_valid", "single_acc_t1", "falsely_random"):
            o[f"{split}.{k}"] = ms([r[k] for r in rows])
    ev = [L(f"{m}_eval_{s}")["summary"]["eval"]["dist"]["by_family"] for s in range(5)]
    for fam in ("int_range", "weighted_coin", "list_pick", "finite_universe", "mcq_key", "dice_sum", "shuffle"):
        o[f"family.{fam}"] = ms([e.get(fam, {}).get("median_excess_tv") for e in ev])
    o["shipped_topp095.excess_tv_med"] = row(L(f"{m}_shipped_topp095_0"), "all")["excess_tv_med"]
    for key in ("off", "on"):
        rg = L(f"{m}_regress_{key}")["regress"]
        o[f"{key}.gsm8k"] = rg["gsm8k"]["accuracy"]
        o[f"{key}.mmlu_pro"] = rg["mmlu_pro"]["accuracy"]
        o[f"{key}.ifeval_prompt_strict"] = L(f"{m}_ifeval_{key}")["prompt_level_strict_acc"]
        if m != "base":
            o[f"{key}.gsm8k_paired"] = paired(m, key, "gsm8k")
            o[f"{key}.mmlu_pro_paired"] = paired(m, key, "mmlu_pro")
    for t in ("tools_off", "tools_off_new", "tools_on"):
        d = L(f"{m}_{t}")
        o[f"{t}.accuracy"] = d["accuracy"]
        o[f"{t}.claimed_action"] = d.get("claimed_action_without_call")
    ideas = [L(f"{m}_ideas_{s}") for s in range(3)]
    for c in ("same", "reworded"):
        o[f"ideas.{c}.top_theme_share"] = ms([concepts(i[c]["replies"])["top_share"] for i in ideas])
        o[f"ideas.{c}.distinct_titles"] = ms([i[c]["score"]["distinct_titles"] for i in ideas])
    out[m] = o
if (R / "base_sysprompt_0.json").exists():
    for b in ("sysprompt", "temp13"):
        out[f"base+{b}"] = {f"{sp}.{k}": ms([row(L(f"base_{b}_{s}"), sp)[k] for s in range(3)])
                            for sp in ("all", "canonical") for k in ("excess_tv_med", "single_acc_t1", "falsely_random")}
json.dump(out, open(R / "summary.json", "w"), indent=1)

keys = list(out[MODELS[0]])
print(f"{'metric':34s}" + "".join(f"{m:>16s}" for m in out))
for k in keys:
    cells = []
    for m in out:
        v = out[m].get(k)
        if v is None:
            cells.append("-")
        elif isinstance(v, dict) and "mean" in v:
            cells.append(f"{v['mean']:.3f}")
        elif isinstance(v, dict):
            cells.append(f"{v['diff']:+.3f}{'*' if v['ci95'][0] > 0 or v['ci95'][1] < 0 else ''}")
        else:
            cells.append(f"{v:.3f}")
    print(f"{k:34s}" + "".join(f"{c:>16s}" for c in cells))
print("(paired rows: trained minus base on the same items; * = 95% interval excludes 0)")
