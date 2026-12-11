"""Paired no-harm checks: the same items for two models, so the difference and an exact McNemar test come from the
items where exactly one of the two is right.

    python fair_dice/scripts/paired_checks.py A=dir B=dir [B=dir ...]   (first model is compared with each other one)
Files: <label>_regress_{off,on}.json (GSM8K, MMLU-Pro per_item) and <label>_ifeval_{off,on}.json (per_prompt).
"""
import json
import math
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
pairs = [a.split("=", 1) for a in sys.argv[1:]] or [["v3", "results/r4checks"], ["base", "results/r3"],
                                                    ["v2coin", "results/r3"]]
(ref, ref_dir), others = pairs[0], pairs[1:]


def L(label, d, name):
    p = FD / d / f"{label}_{name}.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def flags(doc, task):
    if task == "ifeval":
        return {r["key"]: bool(r["prompt_level_strict_acc"]) for r in doc["per_prompt"]} if "per_prompt" in doc and \
            doc["per_prompt"] and "prompt_level_strict_acc" in doc["per_prompt"][0] else None
    return {r["id"]: bool(r["correct"]) for r in doc["regress"][task]["per_item"]}


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


for label, d in others:
    print(f"== {ref} vs {label}")
    for mode in ("off", "on"):
        for task, name in (("gsm8k", f"regress_{mode}"), ("mmlu_pro", f"regress_{mode}"), ("ifeval", f"ifeval_{mode}")):
            a_doc, b_doc = L(ref, ref_dir, name), L(label, d, name)
            if not a_doc or not b_doc:
                continue
            fa, fb = flags(a_doc, task), flags(b_doc, task)
            if fa is None or fb is None:
                print(f"   {task:8s} {mode:3s} per-item flags missing")
                continue
            keys = sorted(set(fa) & set(fb))
            a_only = sum(fa[k] and not fb[k] for k in keys)
            b_only = sum(fb[k] and not fa[k] for k in keys)
            acc_a = sum(fa[k] for k in keys) / len(keys)
            acc_b = sum(fb[k] for k in keys) / len(keys)
            print(f"   {task:8s} {mode:3s} n={len(keys):5d}  {ref} {acc_a:.3f}  {label} {acc_b:.3f}  diff {acc_a - acc_b:+.3f}"
                  f"  right only in {ref}: {a_only}, only in {label}: {b_only}, McNemar p={mcnemar_p(a_only, b_only):.3f}")
