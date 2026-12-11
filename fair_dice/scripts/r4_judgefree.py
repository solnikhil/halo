"""Judge-free open-ended measures for every model, seed 0 held-out file: distinct replies per 10 by NoveltyBench's
v1.0 classifier (yimingzhang/deberta-v3-large-generation-similarity), Vendi score (bge-small embeddings), mean reply
length; and for the hackathon brief: distinct titles, keyword theme shares (fd/eval/ideas.py CONCEPTS).

    python fair_dice/scripts/r4_judgefree.py [results dir, default fair_dice/results/r4judge]
Reads <stem>_judged.json (the eval's own scores are kept in the judged copies).
"""
import json
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else FD / "results" / "r4judge"
FILES = {"base": "base_open_0", "v2coin": "v2coin_open_0", "v3": "v3_open_0", "v3h": "v3h_open_0", "v3q": "v3q_open_0",
         "base+prompt": "base_open_sysdiverse_0", "base+T1.3": "base_open_temp13_0"}
SUITES = ["novelty_curated", "novelty_wildchat", "open_eval"]

out = {}
for label, stem in FILES.items():
    p = R / f"{stem}_judged.json"
    if not p.exists():
        continue
    d = json.load(open(p, encoding="utf-8"))
    o = {}
    for s in SUITES:
        v = d["suites"][s]
        o[s] = {"distinct_classifier": v["mean_distinct"], "vendi": v["mean_vendi"], "all_same": v["all_same_rate"]}
        reps = [len(x) for r in d["per_prompt"] if r["suite"] == s for x in r["replies"]]
        o[s]["mean_chars"] = sum(reps) / len(reps)
    for cond in ("same", "reworded"):
        h = d["hackathon"][cond]
        o[f"hackathon_{cond}"] = {"distinct_classifier": h["distinct"], "vendi": h["vendi"],
                                  "top_theme_share": h["themes"]["top_share"],
                                  "top_theme": next(iter(h["themes"]["shares"])),
                                  "themes_used": h["themes"]["n_concepts_used"]}
    out[label] = o

print(f"{'model':12s}" + "".join(f"{s[:16]:>34s}" for s in SUITES))
for m, o in out.items():
    print(f"{m:12s}" + "".join(f"{'d%.2f v%.2f same%.2f len%4.0f' % (o[s]['distinct_classifier'], o[s]['vendi'], o[s]['all_same'], o[s]['mean_chars']):>34s}"
                              for s in SUITES))
print("\nhackathon (100 replies): classifier distinct, Vendi, largest keyword theme share (theme)")
for m, o in out.items():
    cells = [f"{c}: d{o[f'hackathon_{c}']['distinct_classifier']} v{o[f'hackathon_{c}']['vendi']:.2f} "
             f"top {o[f'hackathon_{c}']['top_theme_share']:.2f} ({o[f'hackathon_{c}']['top_theme']})" for c in ("same", "reworded")]
    print(f"{m:12s}" + "   ".join(cells))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
