"""Paired differences between the released model (v3) and the base model with the "be diverse" system prompt, on
every held-out open-ended suite (seed 0): distinct ideas, quality, utility, 95% bootstrap over prompts.

    python fair_dice/scripts/r4_vs_prompt.py [judged dir, default results/r4judge]
"""
import json
import random
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else FD / "results" / "r4judge"


def recs(stem):
    d = json.load(open(R / f"{stem}_judged.json", encoding="utf-8"))
    out = {}
    for r in d["per_prompt"]:
        q = [x for x in r["quality"] if x is not None]
        out[(r["suite"], r["id"])] = {"distinct": r["distinct_llm"], "quality": sum(q) / len(q) if q else None,
                                      "utility": r["utility_llm"]}
    return out


def boot(d, n=4000):
    rng = random.Random(0)
    b = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), b[int(0.025 * n)], b[int(0.975 * n)]


a, b = recs("v3_open_0"), recs("base_open_sysdiverse_0")
for suite in ("novelty_curated", "novelty_wildchat", "open_eval"):
    keys = [k for k in a if k[0] == suite and k in b]
    cells = []
    for m in ("distinct", "quality", "utility"):
        d = [a[k][m] - b[k][m] for k in keys if a[k][m] is not None and b[k][m] is not None]
        mean, lo, hi = boot(d)
        cells.append(f"{m} {mean:+.2f} [{lo:+.2f},{hi:+.2f}]")
    print(f"v3 minus base+prompt  {suite:18s} n={len(keys):3d}  " + "  ".join(cells))
