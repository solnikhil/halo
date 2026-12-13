"""Print a compact table from one or more fd.eval result files.

    python -m fd.eval.report results/a.json results/b.json ...
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from ..gen.core import generate


def _v(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d.get("value") if isinstance(d, dict) and "value" in d else d


def row(res: dict, split: str) -> dict:
    s = res.get("summary", {}).get(split, {})
    return {"excess_tv_med": _v(s, "dist", "median_excess_tv"), "dist_valid": _v(s, "dist", "mean_valid_rate"),
            "mode_share": _v(s, "dist", "mean_mode_share"), "single_acc_t1": _v(s, "single", "acc_t1"),
            "single_acc_greedy": _v(s, "single", "acc_greedy"), "falsely_random": _v(s, "single", "falsely_random_rate"),
            "open_top1": _v(s, "open", "top1_share")}


def main(argv=None) -> int:
    files = argv if argv is not None else sys.argv[1:]
    cols = ["excess_tv_med", "dist_valid", "mode_share", "single_acc_t1", "single_acc_greedy", "falsely_random", "open_top1"]
    print(f"{'file':34s} {'split':10s} " + " ".join(f"{c:>17s}" for c in cols))
    for f in files:
        res = json.load(open(f, encoding="utf-8"))
        for split in res.get("summary", {}):
            r = row(res, split)
            print(f"{f[-34:]:34s} {split:10s} " + " ".join(f"{'-' if r[c] is None else round(r[c], 3):>17}" for c in cols))
        for task, g in (res.get("regress") or {}).items():
            print(f"{f[-34:]:34s} {task:10s} accuracy {g['accuracy']:.3f} wilson95 {[round(x, 3) for x in g['wilson95']]} "
                  f"n={g['n_scored']} format_miss={g['format_miss']} errors={g['n_errors']}")
    return 0


def one_to_ten_counts(results):
    """Pool the six canonical 1–10 phrasings using each run's own ID namespace."""
    counts = Counter()
    seen = set()
    for result in results:
        seed = result["seed"]
        if seed in seen:
            raise ValueError(f"duplicate seed {seed}")
        seen.add(seed)
        ids = {
            item["id"] for item in generate("canonical", seed, 150)
            if item["kind"] == "dist" and item["support"] == [str(i) for i in range(1, 11)]
        }
        rows = [row for row in result["per_item"] if row["id"] in ids]
        if len(ids) != 6 or len(rows) != 6 or {r["id"] for r in rows} != ids:
            raise ValueError(f"expected six distinct canonical 1–10 prompts at seed {seed}")
        for row in rows:
            if sum(row["counts"].values()) != 100:
                raise ValueError(f"incomplete draws for {row['id']}")
            counts.update(row["counts"])
    if seen != set(range(5)):
        raise ValueError("expected eval seeds 0 through 4")
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
