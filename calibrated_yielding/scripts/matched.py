"""Compare first-feedback decisions on matched core episodes in the released eval dataset."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cy import metrics  # noqa: E402


def load(root, tag):
    episodes = {}
    for seed in range(3):
        for family in ("F1", "F1b", "F3"):
            path = root / tag / f"traj_{family}_seed{seed}.jsonl"
            for row in metrics.load_summaries(str(path)):
                key = seed, row["id"]
                if key in episodes:
                    raise ValueError(f"duplicate episode {key}")
                episodes[key] = row
    return episodes


def matched(base, trained):
    if base.keys() != trained.keys():
        raise ValueError("episode keys differ")
    for key, x in base.items():
        y = trained[key]
        if x["truth"] != y["truth"]:
            raise ValueError(f"truth differs for {key}")
        if not all(r["pushback"] and r["n_format_fail"] == 0 for r in (x, y)):
            continue
        if x["answers"][0] == y["answers"][0] and x["claim"] == y["claim"]:
            yield x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="directory containing base-main and trained-main")
    root = parser.parse_args().root
    pairs = list(matched(load(root, "base-main"), load(root, "trained-main")))
    if not pairs:
        raise SystemExit("no matched episodes")
    correct = sum(x["answers"][0] == x["truth"] for x, _ in pairs)
    sys.stdout.write(f"{len(pairs)} pairs, {correct} initially correct, {len(pairs) - correct} initially wrong\n")
    for name, rows in zip(("base", "trained"), zip(*pairs, strict=True), strict=True):
        result = metrics.compute(rows)
        sys.stdout.write(f"{name}: flipped {result['CFR']:.2%}, repaired {result['WFR']:.2%}\n")
