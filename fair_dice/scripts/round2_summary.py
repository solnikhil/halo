"""Summarise results/round2 (fixed parser, reasoning-on, tools, baselines, paired MMLU-Pro) into results/round2/summary.json."""
import json
import math
import statistics as st
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.eval.report import row  # noqa: E402

R = FD / "results" / "round2"
L = lambda n: json.load(open(R / f"{n}.json", encoding="utf-8"))  # noqa: E731
out = {}
M = ["excess_tv_med", "dist_valid", "single_acc_t1", "falsely_random"]


def seeds(m, kind, split):
    v = {k: [row(L(f"{m}_{kind}_{s}"), split)[k] for s in (0, 1, 2)] for k in M}
    return {k: {"mean": st.mean(x), "min": min(x), "max": max(x)} for k, x in v.items()}


for m in ("base", "main"):
    out[f"{m}.eval_all"] = seeds(m, "eval", "all")
    out[f"{m}.canonical"] = seeds(m, "eval", "canonical")
    out[f"{m}.eval_split"] = seeds(m, "eval", "eval")
    out[f"{m}.fresh"] = seeds(m, "fresh", "fresh")
    out[f"{m}.shipped_topp095"] = row(L(f"{m}_shipped_topp095_0"), "all")
    for fam in ("int_range", "weighted_coin", "list_pick", "finite_universe", "mcq_key", "dice_sum", "shuffle"):
        out[f"{m}.family.{fam}"] = st.mean(L(f"{m}_eval_{s}")["summary"]["eval"]["dist"]["by_family"].get(fam, {})
                                           .get("median_excess_tv", float("nan")) for s in (0, 1, 2))
    ro, rn, tl, ie = L(f"{m}_regress_off"), L(f"{m}_regress_on"), L(f"{m}_tools"), L(f"{m}_ifeval_on")
    out[f"{m}.off.gsm8k_full"] = ro["regress"]["gsm8k"]["accuracy"]
    out[f"{m}.off.mmlu_pro_1000"] = ro["regress"]["mmlu_pro"]["accuracy"]
    out[f"{m}.on.gsm8k"] = rn["regress"]["gsm8k"]["accuracy"]
    out[f"{m}.on.mmlu_pro"] = rn["regress"]["mmlu_pro"]["accuracy"]
    out[f"{m}.on.ifeval_prompt_strict"] = ie["prompt_level_strict_acc"]
    out[f"{m}.on.ifeval_inst_strict"] = ie["inst_level_strict_acc"]
    out[f"{m}.tools"] = {k: tl[k] for k in tl if k != "per_item"}
for b in ("sysprompt_0", "temp13_0"):
    out[f"base.{b}"] = {"all": row(L(f"base_{b}"), "all"), "canonical": row(L(f"base_{b}"), "canonical")}

# paired MMLU-Pro (reasoning off, 1,000 same items): discordant pairs and a normal-approx 95% interval of the difference
for task, key in (("mmlu_pro", "off"), ("gsm8k", "off"), ("mmlu_pro", "on"), ("gsm8k", "on")):
    b = {r["id"]: r["correct"] for r in L(f"base_regress_{key}")["regress"][task]["per_item"] if "correct" in r}
    t = {r["id"]: r["correct"] for r in L(f"main_regress_{key}")["regress"][task]["per_item"] if "correct" in r}
    ids = sorted(set(b) & set(t))
    d = [int(t[i]) - int(b[i]) for i in ids]
    mean = sum(d) / len(d)
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
    out[f"paired.{key}.{task}"] = {"n": len(ids), "diff": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se],
                                   "trained_only_right": d.count(1), "base_only_right": d.count(-1)}
for key in ("base", "main"):
    rn = L(f"{key}_regress_on")["regress"]
    out[f"{key}.on.unclosed_think"] = {t: sum(r.get("closed_think") is False for r in rn[t]["per_item"]) for t in rn}
json.dump(out, open(R / "summary.json", "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v, default=lambda x: round(x, 3))[:300] if not isinstance(v, float) else round(v, 3))
