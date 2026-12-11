"""Upload fair_dice/cards/model.md as the README of the release model repo. Refuses a public repo unless
--allow-public is given (for the final update after publishing).

Usage: python upload_model_card.py [--repo iNinjaOP/nemotron-3-nano-4b-fair-dice] [--allow-public]
"""
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi  # noqa: E402

FD = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="iNinjaOP/nemotron-3-nano-4b-fair-dice")
ap.add_argument("--allow-public", action="store_true")
a = ap.parse_args()
api = HfApi()
if not a.allow_public:
    assert api.repo_info(a.repo).private, f"{a.repo} is public; refusing"
info = api.upload_file(path_or_fileobj=str(FD / "cards" / "model.md"), path_in_repo="README.md", repo_id=a.repo,
                       commit_message="Model card: round 4 (open-ended rows), v3 released")
print("uploaded card", a.repo, info.oid if hasattr(info, "oid") else info)
print("now at", api.model_info(a.repo).sha)
