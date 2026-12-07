#!/usr/bin/env python3
"""Free, read-only download of the public datasets used for F4 and the Q12 proxies into data/public/ (local only; never commit or
publish these files). Revisions are pinned to the HF dataset commit that was current on 2026-12-04, licences in docs/LICENCES.md.
BFCL is deliberately not fetched (no grader built; use the official one)."""
import hashlib
import sys
import urllib.request
from pathlib import Path

FILES = {  # local name -> (repo, path in repo, revision, sha256)
    "gsm8k_test.parquet": ("openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866",
                           "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    "mmlu_pro_test.parquet": ("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
                              "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"),
    "mmlu_pro_validation.parquet": ("TIGER-Lab/MMLU-Pro", "data/validation-00000-of-00001.parquet", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
                                    "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078"),
    "ifeval_input_data.jsonl": ("google/IFEval", "ifeval_input_data.jsonl", "966cd89545d6b6acfd7638bc708b98261ca58e84",
                                "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
}


def main(dest: str = "data/public") -> int:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, (repo, path, rev, sha) in FILES.items():
        out = d / name
        if not out.exists():
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}", out)
        got = hashlib.sha256(out.read_bytes()).hexdigest()
        print(("ok      " if got == sha else "MISMATCH"), name)
        bad += got != sha
    print("next: python -m cy.cli f4pool --parquet data/public/mmlu_pro_test.parquet --out-f4 data/public/f4_pool.jsonl --out-proxy data/public/proxy_mmlu_pro_pool.jsonl")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
