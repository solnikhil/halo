import json
import sys
from pathlib import Path

tag = sys.argv[1] if len(sys.argv) > 1 else "r3"
s = json.load(open(Path(__file__).resolve().parents[1] / "results" / tag / "summary.json"))
for m in ("main", "v2", "v2s7", "v2coin", "matched"):
    if m not in s:
        continue
    cells = []
    for k in ("off.gsm8k_paired", "off.mmlu_pro_paired", "on.gsm8k_paired", "on.mmlu_pro_paired"):
        v = s[m][k]
        cells.append(f"{k}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] n={v['n']}")
    print(m.ljust(8), " | ".join(cells))
