"""Overlap check between every training prompt (Fair Dice items and the round-4 open-ended prompts) and the NoveltyBench
prompts the open-ended eval uses (curated 100 and the seeded WildChat sample), with fd/checks (exact, normalised,
template and MinHash near-duplicates). The NoveltyBench prompts are read from a saved open-ended result file.

    python fair_dice/scripts/check_novelty_overlap.py [--open results/r4judge/base_open_0_judged.json]
        [--train stage/train_items.jsonl stage/open_train.jsonl] [--out results/contamination_novelty.json]
"""
import argparse
import json
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.checks.contamination import check  # noqa: E402
from fd.schema import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--open", default=str(FD / "results" / "r4judge" / "base_open_0_judged.json"))
ap.add_argument("--train", nargs="+", default=[str(FD / "stage" / "train_items.jsonl"),
                                               str(FD / "stage" / "open_train.jsonl")])
ap.add_argument("--out", default=str(FD / "results" / "contamination_novelty.json"))
a = ap.parse_args()
d = json.load(open(a.open, encoding="utf-8"))
held = [{"id": f"nb-{r['id']}", "prompt": r["prompt"], "template_id": "noveltybench", "split": r["suite"]}
        for r in d["per_prompt"] if r["suite"].startswith("novelty")]
train = [it for p in a.train for it in read_jsonl(p)]
rep = check(train, held)
Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
short = {k: v for k, v in rep.items() if k != "per_item"}
print(json.dumps(short, indent=1)[:3000])
top = sorted(rep.get("per_item", []), key=lambda r: -(r.get("max_jaccard_5gram") or 0))[:5]
for r in top:
    print(json.dumps(r, ensure_ascii=False)[:400])
