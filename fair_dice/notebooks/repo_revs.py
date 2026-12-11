"""Print the current commit and file list of Hub model repos.

Usage: python repo_revs.py REPO [REPO ...]
"""
import sys
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi  # noqa: E402

api = HfApi()
for repo in sys.argv[1:]:
    info = api.model_info(repo, files_metadata=True)
    files = {s.rfilename: s.size for s in info.siblings}
    print(repo, info.sha, info.last_modified, "private" if info.private else "public")
    for name, size in sorted(files.items()):
        print(f"   {name}  {size}")
