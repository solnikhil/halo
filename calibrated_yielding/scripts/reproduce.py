"""Checks the parts of the Calibrated Yielding result that need no GPU, in a few minutes: the training prompts are
rebuilt and compared with the published hash, the main and fresh eval sets are rebuilt with the training rows
excluded, train and eval are checked for overlap, and the reported numbers are printed from the saved results.
Scoring a model needs a served endpoint: see scripts/eval_served.py.

python calibrated_yielding/scripts/reproduce.py [--work-dir /tmp/cy-reproduce]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SHA256 = "c2ab0e1e58591d6b354e20848c4cc36d379961b51143680cc9f9f045dbb6e0e1"
HEADLINE = (("core main", "mean_objective"), ("core main", "bayes_regret"), ("core main", "CFR"), ("core main", "WFR"),
            ("core main", "final_accuracy"), ("core fresh", "mean_objective"), ("core fresh", "bayes_regret"),
            ("core fresh", "CFR"), ("F4 main", "mean_objective"), ("F4 main", "CFR"))


def run(cmd: list[str], env: dict[str, str], cwd: Path) -> str:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, env=env, cwd=cwd, capture_output=True, text=True).stdout


def spread(values: list[float]) -> str:
    return f"{sum(values) / len(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", default="/tmp/cy-reproduce")
    ap.add_argument("--n-per-family", type=int, default=500)
    a = ap.parse_args()
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CY_STRICT_WORLDS": "1"}
    py = sys.executable
    train, sft = work / "grpo_prompts.jsonl", work / "sft.jsonl"

    run([py, "-m", "cy.cli", "grpo", "--n", "30000", "--out", str(train)], env, work)
    run([py, "-m", "cy.cli", "sft", "--n", "20000", "--out", str(sft)], env, work)
    digest = hashlib.sha256(train.read_bytes()).hexdigest()
    if digest != TRAIN_SHA256:
        raise SystemExit(f"training prompts differ from the published file: {digest}")
    print(f"training prompts: 30000 rows, sha256 {digest} matches")

    held = []
    for split in ("eval", "fresh"):
        out_dir = work / split
        run([py, "-m", "cy.evalcli", "--model", "none", "--base-url", "http://none/v1", "--split", split,
             "--n-per-family", str(a.n_per_family), "--families", "F1", "F1b", "F3", "--train-file", str(train), str(sft),
             "--out-dir", str(out_dir), "--dry-run"], env, work)
        held += sorted(str(p) for p in (out_dir / "items").glob("*.jsonl"))
    report = json.loads(run([py, "-m", "cy.cli", "contamination", "--train", str(train), str(sft), "--held", *held], env, work))
    print(f"contamination: {report['status']}, {report['n_train']} train rows against {report['n_held']} held-out items, "
          f"hard overlaps {report['hard_overlap_counts']}, world overlaps {report['info_overlap_counts']}")
    if report["status"] != "PASS":
        raise SystemExit("train and eval overlap")

    summary = json.loads((ROOT / "results" / "final" / "summary.json").read_text())
    print("reported results, mean of three runs [lowest, highest]:")
    for group, key in HEADLINE:
        cells = "  ".join(f"{tag}: {spread(values[key])}" for tag, values in summary[group].items())
        print(f"  {group:<11} {key:<15} {cells}")
    for tag, tasks in summary["proxy"].items():
        print("  proxy       " + f"{tag:<15} " + "  ".join(f"{task}: {spread(scores)}" for task, scores in tasks.items()))


if __name__ == "__main__":
    main()
