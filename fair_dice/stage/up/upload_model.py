"""Runs in an HF CPU job with the run bucket mounted at /runs: copy the merged checkpoint and the last LoRA adapter of
$FD_RUN_DIR into the (already private) model repo $FD_REPO. Refuses to upload into a public repo."""
import os

from huggingface_hub import HfApi

api = HfApi()
repo = os.environ["FD_REPO"]
run = os.environ.get("FD_RUN_DIR", "/runs/fd-nemotron-main")
assert api.repo_info(repo).private, f"{repo} is not private; refusing to upload"
api.upload_folder(repo_id=repo, folder_path=f"{run}/merged", commit_message="Merged LoRA SFT checkpoint",
                  ignore_patterns=["original_adapter_config/*", "README.md"])
cks = sorted(os.listdir(f"{run}/adapters"), key=lambda s: int(s.split("-")[1]))
api.upload_folder(repo_id=repo, folder_path=f"{run}/adapters/{cks[-1]}", path_in_repo="adapter",
                  allow_patterns=["adapter_*", "*.json"], commit_message=f"LoRA adapter {cks[-1]}")
print("UPLOADED", repo, cks[-1], [f.rfilename for f in api.model_info(repo, files_metadata=False).siblings])
