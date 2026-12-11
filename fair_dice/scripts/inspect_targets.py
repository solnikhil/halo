import json
import random
import statistics as st
from collections import Counter
from pathlib import Path

S = Path(__file__).resolve().parents[1] / "stage"
recs = [json.loads(l) for f in ("open_targets_scored_a.jsonl", "open_targets_scored_b.jsonl")
        for l in open(S / f, encoding="utf-8")]
scores = [s for r in recs for s in r["scores"]]
print("prompts", len(recs), "targets", len(scores), "score histogram", sorted(Counter(scores).items()))
first = [r["scores"][0] for r in recs if r["scores"]]
later = [s for r in recs for s in r["scores"][1:]]
print("mean score of answer 0 (plain)", round(st.mean(first), 2), "| answers 1-15", round(st.mean(later), 2))
by_pos = [st.mean(r["scores"][k] for r in recs if len(r["scores"]) > k) for k in range(16)]
print("mean score by position", [round(x, 2) for x in by_pos])
for r in random.Random(11).sample(recs, 4):
    print("PROMPT:", r["prompt"])
    for t, s in list(zip(r["targets"], r["scores"]))[:7]:
        print(f"   [{s}]", t[:140].replace("\n", " "))
