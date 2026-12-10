"""Download the pinned public regression inputs and check their sha256 (revisions as in the first entry's fetch_public.py).

    python -m fd.eval.fetch [--dest data/public]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

FILES = {
    "gsm8k_test.parquet": ("openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866"),
    "mmlu_pro_test.parquet": ("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/public")
    a = ap.parse_args(argv)
    d = Path(a.dest)
    d.mkdir(parents=True, exist_ok=True)
    for name, (repo, path, rev) in FILES.items():
        out = d / name
        if not out.exists():
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}", out)
        print(name, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
