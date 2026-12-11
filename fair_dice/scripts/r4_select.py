"""Round-4 selection, from the Qwen3-32B (bf16) judge files: distinct ideas per 10 replies (judge groups), mean quality
1-10 and NoveltyBench utility for every model, on the dev split (3 seeds, chosen on) and on the held-out file (open_0,
reported only). Paired bootstrap differences (prompt-level resampling, matched on seed and prompt id) against v2coin and
base.

    python fair_dice/scripts/r4_select.py [judged dir, default fair_dice/results/r4judge]
"""
import json
import random
import statistics as st
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else FD / "results" / "r4judge"
MODELS = ["base", "v2coin", "v3", "v3h", "v3q"]
BASELINES = {"base+prompt": "base_open_sysdiverse_0", "base+T1.3": "base_open_temp13_0"}


def load(stem):
    p = R / f"{stem}_judged.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def metrics(rec):
    q = [x for x in rec["quality"] if x is not None]
    return {"distinct": rec["distinct_llm"], "quality": st.mean(q) if q else None, "utility": rec["utility_llm"]}


def records(stems):
    """-> {(seed, suite, id): metrics} over the given judged files."""
    out = {}
    for stem in stems:
        d = load(stem)
        if d is None:
            continue
        for r in d["per_prompt"]:
            out[(d["seed"], r["suite"], r["id"])] = metrics(r)
    return out


def mean(rs, k):
    v = [m[k] for m in rs.values() if m[k] is not None]
    return sum(v) / len(v) if v else float("nan")


def paired(a, b, k, n_boot=4000, seed=0):
    keys = [x for x in a if x in b and a[x][k] is not None and b[x][k] is not None]
    if not keys:
        return None
    d = [a[x][k] - b[x][k] for x in keys]
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(rng.choices(d, k=n)) / n for _ in range(n_boot))
    return sum(d) / n, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], n


def fmt_diff(r):
    return "-" if r is None else f"{r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}]"


def table(title, sets, suites):
    print(f"\n== {title}")
    for suite in suites:
        rows = {m: {k: v for k, v in rs.items() if k[1] == suite} for m, rs in sets.items()}
        rows = {m: rs for m, rs in rows.items() if rs}
        if not rows:
            continue
        print(f"-- {suite}  (prompt sets per model: " + ", ".join(f"{m} {len(rs)}" for m, rs in rows.items()) + ")")
        print(f"{'model':14s}{'distinct':>10s}{'quality':>10s}{'utility':>10s}"
              f"{'utility - v2coin':>24s}{'utility - base':>24s}{'quality - base':>24s}")
        for m, rs in rows.items():
            vs_v2 = paired(rs, rows["v2coin"], "utility") if "v2coin" in rows and m != "v2coin" else None
            vs_b = paired(rs, rows["base"], "utility") if "base" in rows and m != "base" else None
            q_b = paired(rs, rows["base"], "quality") if "base" in rows and m != "base" else None
            print(f"{m:14s}{mean(rs, 'distinct'):10.2f}{mean(rs, 'quality'):10.2f}{mean(rs, 'utility'):10.2f}"
                  f"{fmt_diff(vs_v2):>24s}{fmt_diff(vs_b):>24s}{fmt_diff(q_b):>24s}")


def per_seed(models):
    print("\n== dev split per seed (distinct / quality / utility)")
    for m in models:
        cells = []
        for s in range(3):
            d = load(f"{m}_open_dev_{s}")
            if d is None:
                cells.append("-")
                continue
            v = d["judge"]["summary"]["open_dev"]
            cells.append(f"{v['mean_distinct_llm']:.2f}/{v['mean_quality']:.2f}/{v['mean_utility']:.2f}"
                         f" inv{v['invalid_partitions']}")
        print(f"{m:10s}" + "".join(f"{c:>28s}" for c in cells))


def side(stem, kind):
    p = R / f"{stem}_judged_{kind}.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def hackathon(stems):
    print("\n== hackathon brief, 100 replies. per10 = ten consecutive sets of 10, grouped like every other suite "
          "(distinct per 10, utility); q = mean quality; one-call = all 100 grouped in one judge answer "
          "(valid?); seq = sequential grouping of the 100")
    for label, stem in stems.items():
        d = load(stem)
        if d is None:
            continue
        s = d["judge"]["summary"]
        ch, sq = side(stem, "chunks"), side(stem, "seq")
        cells = []
        for c in ("same", "reworded"):
            k = f"hackathon_{c}"
            if k not in s:
                continue
            per10 = (f"per10 {ch['summary'][k]['mean_distinct_per_10']:.1f} u{ch['summary'][k]['mean_utility']:.2f}"
                     if ch else "per10 -")
            seq = f"seq {sq['summary'][k]['distinct_seq_of_100']}" if sq else "seq -"
            cells.append(f"{c}: {per10} q{s[k]['mean_quality']:.2f} one-call {s[k]['distinct_llm_of_100']}"
                         f"{'' if s[k]['partition_valid'] else '(invalid)'} {seq}")
        print(f"{label:14s}" + "   |   ".join(cells))
    for stem in ("base_open_0", "v3_open_0"):
        sq = side(stem, "seq")
        if sq and "open_eval" in sq["summary"]:
            v = sq["summary"]["open_eval"]
            print(f"   check, held-out categories, {stem}: sequential {v['mean_distinct_seq']:.2f} vs one-call "
                  f"{v['mean_distinct_llm']:.2f} distinct per 10 (n={v['n']}, failures {v['fails']})")


dev = {m: records([f"{m}_open_dev_{s}" for s in range(3)]) for m in MODELS}
dev = {m: rs for m, rs in dev.items() if rs}
per_seed([m for m in MODELS if m in dev])
table("dev split, 3 seeds pooled (selection)", dev, ["open_dev"])
held = {m: records([f"{m}_open_0"]) for m in MODELS} | {b: records([s]) for b, s in BASELINES.items()}
held = {m: rs for m, rs in held.items() if rs}
table("held-out file open_0, seed 0 (reported, not chosen on)", held,
      ["novelty_curated", "novelty_wildchat", "open_eval"])
hackathon({m: f"{m}_open_0" for m in MODELS} | BASELINES)
print("\ndistinct = ideas per 10 replies; quality = judge score 1-10; utility = NoveltyBench (repeats score 0, "
      "patience 0.8). Brackets: 95% paired bootstrap interval over prompts.")
