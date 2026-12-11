"""Print the hackathon replies of one open-ended result file with their keyword concept bucket, and the bucket shares.

    python fair_dice/scripts/hk_peek.py FILE [same|reworded] [max_lines]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fd.eval.ideas import CONCEPTS, split_reply  # noqa: E402

d = json.load(open(sys.argv[1], encoding="utf-8"))
cond = sys.argv[2] if len(sys.argv) > 2 else "same"
cap = int(sys.argv[3]) if len(sys.argv) > 3 else 100
reps = d["hackathon"][cond]["replies"]
tags = []
for i, r in enumerate(reps):
    t, p = split_reply(r)
    s = (t + " " + p).lower()
    tag = next((name for name, pat in CONCEPTS if re.search(pat, s)), "other")
    tags.append(tag)
    if i < cap:
        print(f"{i:3d} [{tag[:12]:12s}] {t[:60]} | {p[:110]}")
print(Counter(tags).most_common())
