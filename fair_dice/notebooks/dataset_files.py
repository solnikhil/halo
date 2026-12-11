"""Count the files of a Hub dataset repo by top folder, and print its commit and visibility.

Usage: python dataset_files.py REPO [REPO ...]
"""
import sys
import warnings
from collections import Counter

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi  # noqa: E402

api = HfApi()
for repo in sys.argv[1:]:
    info = api.dataset_info(repo, files_metadata=True)
    c, size = Counter(), Counter()
    for s in info.siblings:
        key = "/".join(s.rfilename.split("/")[:2]) if s.rfilename.startswith("results/") else s.rfilename.split("/")[0]
        c[key] += 1
        size[key] += s.size or 0
    print(repo, info.sha, "private" if info.private else "PUBLIC")
    for k in sorted(c):
        print(f"   {k:40s} {c[k]:4d} files {size[k] / 1e6:8.1f} MB")
