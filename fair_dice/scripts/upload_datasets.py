"""Upload the Fair Dice train and eval datasets (and cards) to their Hub repos. Refuses a repo that is not private
unless --allow-public is given (for the final update after publishing).

    python fair_dice/scripts/upload_datasets.py [--only train|eval]
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

FD = Path(__file__).resolve().parents[1]
TRAIN, EVAL = "iNinjaOP/fair-dice-train", "iNinjaOP/fair-dice-eval"


def stage_train(d: Path):
    s = FD / "stage"
    for f in ("train_main.jsonl", "train_ablate.jsonl", "train_items.jsonl", "train_main.manifest.json",
              "train_ablate.manifest.json", "train_v2.jsonl", "train_v2coin.jsonl", "train_matched.jsonl",
              "train_v2.manifest.json", "tool_rows.jsonl",
              # round 4: the released model's set, the two other open-ended mixes, the prompts and every scored target
              "train_v3.jsonl", "train_v3h.jsonl", "train_v3q.jsonl", "train_v3.manifest.json", "open_train.jsonl",
              "open_targets_scored_a.jsonl", "open_targets_scored_b.jsonl"):
        shutil.copy(s / f, d / f)
    shutil.copy(FD / "results/base-s0/base_replay_3000.json", d / "replay_gsm8k_base.jsonl")
    shutil.copy(FD / "cards/train_dataset.md", d / "README.md")


def stage_eval(d: Path):
    (d / "items").mkdir()
    s = FD / "stage"
    for src, dst in (("eval_s0.jsonl", "eval_seed0.jsonl"), ("eval_s1.jsonl", "eval_seed1.jsonl"),
                     ("eval_s2.jsonl", "eval_seed2.jsonl"), ("canonical.jsonl", "canonical.jsonl"),
                     ("fresh_s0.jsonl", "fresh_seed0.jsonl"), ("dev.jsonl", "dev.jsonl"),
                     ("open_eval.jsonl", "open_eval.jsonl"), ("open_dev.jsonl", "open_dev.jsonl"),
                     ("open_fresh.jsonl", "open_fresh.jsonl")):
        shutil.copy(s / src, d / "items" / dst)
    (d / "results").mkdir()
    for sub in ("final-base", "final-main", "final-ablate", "extra", "round2", "r3", "r4", "r4judge", "r4checks"):
        if (FD / "results" / sub).exists():
            shutil.copytree(FD / "results" / sub, d / "results" / (sub.replace("final-", "")))
    for f in ("summary.json", "contamination.json", "contamination_open.json", "contamination_novelty.json",
              "r4_tables.txt"):
        if (FD / "results" / f).exists():
            shutil.copy(FD / "results" / f, d / "results" / f)
    shutil.copy(FD / "cards/eval_dataset.md", d / "README.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("train", "eval"))
    ap.add_argument("--allow-public", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    for repo, stage in ((TRAIN, stage_train), (EVAL, stage_eval)):
        if a.only and a.only not in repo:
            continue
        if not a.allow_public:
            assert api.repo_info(repo, repo_type="dataset").private, f"{repo} is public; refusing"
        with tempfile.TemporaryDirectory() as t:
            stage(Path(t))
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=t, commit_message="Fair Dice data and card")
        print("uploaded", repo, [f.rfilename for f in api.dataset_info(repo).siblings][:20])


if __name__ == "__main__":
    main()
