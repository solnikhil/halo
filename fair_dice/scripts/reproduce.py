"""Checks the parts of the Fair Dice result that need no GPU, in a few minutes, from a clean checkout:

1. rebuild the training items and every SFT set (round 1: main and the no-look-alike ablation; round 3: v2, v2coin
   and the matched control; round 4: v3 (the released model), v3h and v3q, from the open-ended prompts rebuilt by
   code and the base model's scored answers saved in results/r4data) and compare their sha256 with the ones the
   training runs used;
2. rebuild the eval sets, the dev split and the open-ended prompts, and check them, and the NoveltyBench prompts the
   open-ended eval uses, against training for exact, normalised, template and near duplicates;
3. print the reported numbers from the saved results: round 4 (the headline), round 3, round 2 and round 1.

Scoring a model needs a served endpoint: ``python fair_dice/scripts/eval.py`` (see fair_dice/README.md).

    python fair_dice/scripts/reproduce.py [--work-dir /tmp/fd-reproduce]
"""

import argparse
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
SHA = {"train_main.jsonl": "6692fac14cbad1022d5094f8fee337b0c54c6488051335e108e674d7a92cdc2e",
       "train_ablate.jsonl": "2144662f0babeb1598dd9d512758f8293b19d36aba610562203e71fddca48eb3"}
SHA3 = {"train_v2.jsonl": "e2532620af96b93171b50ee7918afca473aa6b277b9381793afa5eb65f36b210",
        "train_v2coin.jsonl": "205aa2041f18417735e0a2be89f6f4061d2b8f706e54879515f0d3d9083862ee",  # the released model
        "train_matched.jsonl": "e44709cae6480b28e857b5f735d06a7c18286d451c2c20ef806225e2d826e4f9"}
SHA4 = {"open_train.jsonl": "4ac5900b1f82afe82b46b32e0669b3ec1e81932e13ea744e27d30fc6ac44d7cd",
        "train_v3.jsonl": "ea0e543e777487b72e02ab4aeea1491be01f505ca6cb662c25dffd464b537224",  # the released model
        "train_v3h.jsonl": "4e791f20c310bb63dd2eeeac4b6fa88d04276b0be8ec3e6da8974af90f38ed9a",
        "train_v3q.jsonl": "9981074b8de24e65e2f89823ad219ebb9fc01fbd76335b31854af9358c47a9b9"}
REPLAY = FD / "results" / "base-s0" / "base_replay_3000.json"
TARGETS = FD / "results" / "r4data"  # base-model open-ended answers with their Qwen3-14B scores (model outputs)


def run(args, cwd):
    print("$", " ".join(map(str, args)), flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env={**os.environ, "PYTHONPATH": str(FD),
                                                                        "PYTHONUTF8": "1"},
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {args}")
    return r.stdout


def check(path: Path, want: str) -> bool:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path.name}: sha256 {got} {'MATCHES' if got == want else 'DIFFERS FROM ' + want}")
    return got == want


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", default="/tmp/fd-reproduce")
    ap.add_argument("--stage-training", action="store_true", help="assemble a self-contained v3 mount under WORK_DIR/stage")
    args = ap.parse_args()
    w = Path(args.work_dir).resolve()
    w.mkdir(parents=True, exist_ok=True)
    run(["-m", "fd.gen", "--split", "train", "--seed", "0", "--n", "3000", "--out", w / "train_items.jsonl"], FD)
    for name, k_single in (("train_main.jsonl", "8"), ("train_ablate.jsonl", "0")):
        run(["-m", "fd.data", "--items", w / "train_items.jsonl", "--replay", REPLAY, "--k-single", k_single,
             "--out", w / name, "--manifest", w / (name + ".manifest.json")], FD)
        if not check(w / name, SHA[name]):
            return 1
    run(["-m", "fd.data.v2", "--out-dir", w], FD)  # round 3: + tool rows, + extra coins, matched control
    for name, want in SHA3.items():
        if not check(w / name, want):
            return 1
    # round 4: + open-ended rows. Prompts come from code; the answers are model outputs, read from results/r4data.
    run(["-m", "fd.gen.open_ended", "--split", "train", "--seed", "0", "--n", "1500", "--out", w / "open_train.jsonl"],
        FD)
    for name in ("open_targets_scored_a.jsonl", "open_targets_scored_b.jsonl"):
        (w / name).write_bytes(gzip.decompress((TARGETS / (name + ".gz")).read_bytes()))
    run(["-m", "fd.data.v3", "--stage", w], FD)
    for name, want in SHA4.items():
        if not check(w / name, want):
            return 1
    held = []
    for split, seed, n in [("eval", s, 150) for s in range(5)] + [("fresh", s, 150) for s in range(5)] + \
            [("canonical", 0, 150), ("dev", 0, 300)]:
        p = w / f"{split}_{seed}.jsonl"
        run(["-m", "fd.gen", "--split", split, "--seed", str(seed), "--n", str(n), "--out", p], FD)
        held.append(p)
    print(run(["-m", "fd.checks", "--train", w / "train_items.jsonl", "--held", *held, "--out",
               w / "contamination.json"], FD)[:1500])
    open_held = []
    for split, n in (("dev", 31), ("eval", 150), ("fresh", 150)):
        p = w / f"open_{split}.jsonl"
        run(["-m", "fd.gen.open_ended", "--split", split, "--seed", "0", "--n", str(n), "--out", p], FD)
        open_held.append(p)
    print(run(["-m", "fd.checks", "--train", w / "train_items.jsonl", w / "open_train.jsonl", "--held", *open_held,
               "--out", w / "contamination_open.json"], FD)[:800])
    print(run([FD / "scripts" / "check_novelty_overlap.py", "--train", w / "train_items.jsonl", w / "open_train.jsonl",
               "--out", w / "contamination_novelty.json"], FD)[:800])
    r = FD / "results"
    print("round 4, the reported numbers (HF Jobs RTX PRO 6000; judge Qwen3-32B bf16; see results/r4_tables.txt):")
    for script in ("r4_select.py", "r4_vs_prompt.py", "nb_seen_types.py", "r4_judgefree.py", "r4_checks.py",
                   "paired_checks.py", "paired_items.py", "family_tv.py"):
        print(run([FD / "scripts" / script], FD)[:8000])
    print("round 3, the reported numbers (Modal H100; six models, 5 item seeds, paired checks, tools, dev split):")
    print(run([FD / "scripts" / "r3_summary.py"], FD)[:12000])
    print(run([FD / "scripts" / "r3_paired.py"], FD))
    print(run([FD / "scripts" / "r3_ifeval_paired.py"], FD))
    print("round 2 (Modal, fixed parser, first reasoning-on and tool checks):")
    print(run([FD / "scripts" / "round2_summary.py"], FD)[:4000])
    print("round 1 (HF Jobs, earlier parser; includes the first no-twin comparison run):")
    print(run(["-m", "fd.eval.compare", f"base={r / 'final-base'}", f"main={r / 'final-main'}",
               f"ablate={r / 'final-ablate'}"], FD))
    if args.stage_training:
        stage = w / "stage"
        stage.mkdir(exist_ok=True)
        for name in ("train_job.sh", "smoke_check.py", "sft_nemotron_v3.yaml"):
            shutil.copyfile(FD / "stage" / name, stage / name)
        shutil.copyfile(w / "train_v3.jsonl", stage / "train_v3.jsonl")
        print(f"Mount {stage} read-only at /stage for v3 training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
