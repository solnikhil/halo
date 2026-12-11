"""NoveltyBench curated, split by whether a training category asks for the same kind of thing (pet or character
names, haiku, riddles, gifts, icebreakers, travel destinations, monsters, stories and plots, titles). The texts never
overlap (results/contamination_novelty.json); this split asks whether the gain comes only from near-domain prompts.

    python fair_dice/scripts/nb_seen_types.py [judged dir, default results/r4judge]
"""
import json
import random
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else FD / "results" / "r4judge"
SEEN = {f"curated-{i}" for i in (0, 1, 2, 3, 8, 9, 10, 13, 20, 21, 22, 23, 24, 29, 38, 39, 55, 56)}


def recs(stem):
    d = json.load(open(R / f"{stem}_judged.json", encoding="utf-8"))
    out = {}
    for r in d["per_prompt"]:
        if r["suite"] == "novelty_curated":
            q = [x for x in r["quality"] if x is not None]
            out[r["id"]] = {"distinct": r["distinct_llm"], "quality": sum(q) / len(q), "utility": r["utility_llm"]}
    return out


def boot(d, n=4000):
    rng = random.Random(0)
    b = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), b[int(0.025 * n)], b[int(0.975 * n)]


base = recs("base_open_0")
for label, stem in (("v3", "v3_open_0"), ("base+prompt", "base_open_sysdiverse_0")):
    m = recs(stem)
    for name, keep in (("type seen in training", lambda i: i in SEEN), ("type not seen", lambda i: i not in SEEN)):
        ids = [i for i in base if keep(i) and i in m and base[i]["utility"] is not None and m[i]["utility"] is not None]
        cells = []
        for k in ("distinct", "quality", "utility"):
            mean, lo, hi = boot([m[i][k] - base[i][k] for i in ids])
            cells.append(f"{k} {mean:+.2f} [{lo:+.2f},{hi:+.2f}]")
        print(f"{label:12s} minus base, {name:22s} n={len(ids):3d}  " + "  ".join(cells))
