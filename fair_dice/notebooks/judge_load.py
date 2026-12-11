"""Workload of the LLM judge per open-ended result file: prompts, replies and characters per suite, the largest
partition prompt, and (for judged files) invalid partitions and the hackathon summary.

Usage: python judge_load.py FILE [FILE ...]
"""
import json
import sys
from collections import defaultdict

grand = 0
for path in sys.argv[1:]:
    d = json.load(open(path, encoding="utf-8"))
    by = defaultdict(lambda: [0, 0, 0, 0])
    for r in d["per_prompt"]:
        b = by[r["suite"]]
        b[0] += 1
        b[1] += len(r["replies"])
        c = sum(len(x) for x in r["replies"])
        b[2] += c
        b[3] = max(b[3], c)
    for cond, s in d.get("hackathon", {}).items():
        c = sum(len(x) for x in s["replies"])
        by["hk_" + cond] = [1, len(s["replies"]), c, c]
    chars = sum(b[2] for b in by.values())
    grand += chars
    print(path, f"total reply chars {chars:,}")
    for k, b in sorted(by.items()):
        print(f"   {k:<14} prompts {b[0]:4d} replies {b[1]:5d} chars {b[2]:>10,} largest set {b[3]:>8,} chars")
    j = d.get("judge")
    if j:
        for k, v in j["summary"].items():
            print("   judged", k, json.dumps(v))
print(f"ALL FILES reply chars {grand:,} (about {grand / 4 / 1e6:.1f}M tokens, judged twice: score and partition)")
