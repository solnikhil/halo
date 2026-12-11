"""Where the released model (v2coin) still falls short: per family, per kind, invalid answers, coin direction."""
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.gen.core import generate  # noqa: E402

R = FD / "results" / "r3"
for m in ("base", "v2coin"):
    dist, single, inval, coin = defaultdict(list), defaultdict(list), Counter(), {"heads": [], "tails": []}
    for s in range(5):
        items = {i["id"]: i for i in generate("eval", s, 150) + generate("canonical", 0, 150)}
        for r in json.load(open(R / f"{m}_eval_{s}.json", encoding="utf-8"))["per_item"]:
            key = f"{r['split'][:5]}/{r['family']}"
            if r["kind"] == "dist":
                dist[key].append((r["excess_tv"], r["valid_rate"]))
                if r["valid_rate"] < 0.9:
                    for t in r.get("examples", [])[:1]:
                        inval[(r["family"], t[:50])] += 1
                it = items.get(r["id"])
                if it and r["family"] == "weighted_coin":
                    ph = it["weights"][it["support"].index("heads")]
                    coin["heads" if ph > 0.5 else "tails"].append(r["excess_tv"])
            elif r["kind"] == "single":
                single[key].append((r["acc_t1"], r["falsely_random"]))
    print(f"===== {m}")
    print("dist  family                excessTV  valid")
    for k in sorted(dist):
        print(f"  {k:28s} {st.median(x[0] for x in dist[k]):.3f}   {st.mean(x[1] for x in dist[k]):.3f}  n={len(dist[k])}")
    print("single family               acc_t1  falsely_random")
    for k in sorted(single):
        print(f"  {k:28s} {st.mean(x[0] for x in single[k]):.3f}   {st.mean(x[1] for x in single[k]):.3f}")
    print("coins: heads-weighted median", round(st.median(coin["heads"]), 3), "tails-weighted", round(st.median(coin["tails"]), 3))
    print("low-valid examples:", inval.most_common(6))
