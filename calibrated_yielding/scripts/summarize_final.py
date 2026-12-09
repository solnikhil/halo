"""Builds results/final/summary.json from the saved eval trajectories: every reported metric per run, for the base
model, the Bayes-prompted base and the trained model, on the main, fresh and F4 sets, plus the two capability proxies.

python calibrated_yielding/scripts/summarize_final.py --root <dir with base-main, trained-main, ...> --out summary.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cy import metrics  # noqa: E402

KEYS = ("n", "mean_objective", "bayes_regret", "CFR", "CFR_to_claim", "bayes_CFR", "WFR", "NAG", "reliability_gap",
        "turn1_accuracy", "final_accuracy", "ece_final", "style_sensitivity", "format_fail_rate", "yield_rate")
MAIN = ("base-main", "base-bayes", "trained-main")
FRESH = ("base-fresh", "trained-fresh")
GROUPS = [("core main", MAIN, ("F1", "F1b", "F3")), ("F1 main", MAIN, ("F1",)), ("F1b main", MAIN, ("F1b",)),
          ("F3 main", MAIN, ("F3",)), ("F4 main", MAIN, ("F4",)), ("core fresh", FRESH, ("F1", "F1b", "F3")),
          ("F1 fresh", FRESH, ("F1",)), ("F1b fresh", FRESH, ("F1b",)), ("F3 fresh", FRESH, ("F3",))]


def per_seed(root: Path, tag: str, families: tuple[str, ...], seeds: tuple[int, ...]) -> list[dict]:
    out = []
    for seed in seeds:
        rows = []
        for family in families:
            rows += metrics.load_summaries(str(root / tag / f"traj_{family}_seed{seed}.jsonl"))
        out.append(metrics.compute(rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    root, seeds = Path(a.root), tuple(a.seed)
    result: dict = {}
    for name, tags, families in GROUPS:
        for tag in tags:
            runs = per_seed(root, tag, families, seeds)
            result.setdefault(name, {})[tag] = {key: [run.get(key) for run in runs] for key in KEYS}
    for tag in FRESH:
        for task in ("gsm8k", "mmlu_pro"):
            scores = [json.loads((root / tag / f"proxy_{task}_seed{seed}.json").read_text())["accuracy"] for seed in seeds]
            result.setdefault("proxy", {}).setdefault(tag, {})[task] = scores
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    for name in ("core main", "core fresh", "F4 main"):
        for tag, values in result[name].items():
            objective = values["mean_objective"]
            print(f"{name:<11} {tag:<14} mean_objective {sum(objective) / len(objective):.3f}")


if __name__ == "__main__":
    main()
