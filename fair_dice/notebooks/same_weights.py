"""Check that two Hub model repos hold byte-identical weight and config files (LFS sha256 or blob id).

Usage: python same_weights.py REPO_A REPO_B
"""
import sys
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi  # noqa: E402

api = HfApi()


def ids(repo):
    info = api.model_info(repo, files_metadata=True)
    return info.sha, {s.rfilename: (s.lfs.sha256 if s.lfs else s.blob_id) for s in info.siblings}


(sa, a), (sb, b) = ids(sys.argv[1]), ids(sys.argv[2])
print(sys.argv[1], sa)
print(sys.argv[2], sb)
bad = 0
for name in sorted(set(a) | set(b)):
    if name in (".gitattributes", "README.md"):
        continue
    same = a.get(name) == b.get(name)
    bad += not same
    print(("same " if same else "DIFF ") + name)
print("ALL SAME" if not bad else f"{bad} DIFFERENT")
