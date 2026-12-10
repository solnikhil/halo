"""Checks the parts of the Fair Dice result that need no GPU, in a few minutes, from a clean checkout:

1. rebuild the training items and both SFT sets (main and the no-look-alike ablation) and compare their sha256 with the
   ones the training runs used;
2. rebuild the eval sets the final runs scored (eval seeds 0-2, canonical, fresh seed 0) and the dev split, and check
   them against training for exact, normalised, template and near duplicates;
3. print the reported numbers from the saved results (mean [min, max] over the 3 seeds).

Scoring a model needs a served endpoint: ``python -m fd.eval`` (see fair_dice/README.md).

    python fair_dice/scripts/reproduce.py [--work-dir /tmp/fd-reproduce]
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
SHA = {"train_main.jsonl": "6692fac14cbad1022d5094f8fee337b0c54c6488051335e108e674d7a92cdc2e",
       "train_ablate.jsonl": "2144662f0babeb1598dd9d512758f8293b19d36aba610562203e71fddca48eb3"}
REPLAY = FD / "results" / "base-s0" / "base_replay_3000.json"


def run(args, cwd):
    print("$", " ".join(map(str, args)), flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env={**os.environ, "PYTHONPATH": str(FD)},
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {args}")
    return r.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", default="/tmp/fd-reproduce")
    w = Path(ap.parse_args().work_dir)
    w.mkdir(parents=True, exist_ok=True)
    run(["-m", "fd.gen", "--split", "train", "--seed", "0", "--n", "3000", "--out", w / "train_items.jsonl"], FD)
    for name, k_single in (("train_main.jsonl", "8"), ("train_ablate.jsonl", "0")):
        run(["-m", "fd.data", "--items", w / "train_items.jsonl", "--replay", REPLAY, "--k-single", k_single,
             "--out", w / name, "--manifest", w / (name + ".manifest.json")], FD)
        got = hashlib.sha256((w / name).read_bytes()).hexdigest()
        print(f"{name}: sha256 {got} {'MATCHES' if got == SHA[name] else 'DIFFERS FROM ' + SHA[name]}")
        if got != SHA[name]:
            return 1
    held = []
    for split, seed, n in (("eval", 0, 150), ("eval", 1, 150), ("eval", 2, 150), ("canonical", 0, 150),
                           ("fresh", 0, 150), ("dev", 0, 300)):
        p = w / f"{split}_{seed}.jsonl"
        run(["-m", "fd.gen", "--split", split, "--seed", str(seed), "--n", str(n), "--out", p], FD)
        held.append(p)
    print(run(["-m", "fd.checks", "--train", w / "train_items.jsonl", "--held", *held, "--out",
               w / "contamination.json"], FD)[:1500])
    r = FD / "results"
    print("round 1 (HF Jobs, earlier parser; includes the no-twin comparison run):")
    print(run(["-m", "fd.eval.compare", f"base={r / 'final-base'}", f"main={r / 'final-main'}",
               f"ablate={r / 'final-ablate'}"], FD))
    print("round 2, the reported numbers (Modal, fixed parser, reasoning on, tool use, baselines, paired checks):")
    print(run([FD / "scripts" / "round2_summary.py"], FD)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
