import json
import math
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "r3"
for key in ("off", "on"):
    b = {r["key"]: r["prompt_level_strict_acc"] for r in json.load(open(R / f"base_ifeval_{key}.json"))["per_prompt"]}
    for m in ("main", "v2", "v2s7", "v2coin", "matched"):
        t = {r["key"]: r["prompt_level_strict_acc"] for r in json.load(open(R / f"{m}_ifeval_{key}.json"))["per_prompt"]}
        d = [int(t[k]) - int(b[k]) for k in b]
        mu = sum(d) / len(d)
        se = math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d))
        print(f"ifeval {key} {m:8s} {mu:+.3f} [{mu - 1.96 * se:+.3f},{mu + 1.96 * se:+.3f}]")
