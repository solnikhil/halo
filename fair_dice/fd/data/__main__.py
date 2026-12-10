"""CLI: ``python -m fd.data --items train.jsonl [more.jsonl ...] --out sft.jsonl [--manifest sft.manifest.json]
[--k-dist 16] [--k-single 4] [--k-open 16] [--seed 0] [--system TEXT] [--replay replay.jsonl] [--allow-split dev]``

Writes Halo SFT rows (``{"messages": [...]}`` per line) and a manifest with counts per family and kind, the output sha256
and the sha256 of every input file. Only ``train`` items are accepted unless ``--allow-split`` adds another split (for
example a dev file used as an SFT validation set)."""

from __future__ import annotations

import argparse
import json
import sys

from ..schema import read_jsonl
from .sft import build, dumps_rows, sha256_file, sha256_text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fd.data", description="build Halo SFT rows from items")
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--k-dist", type=int, default=16)
    ap.add_argument("--k-single", type=int, default=4)
    ap.add_argument("--k-open", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--system")
    ap.add_argument("--replay", nargs="*", default=[])
    ap.add_argument("--allow-split", action="append", default=[])
    a = ap.parse_args(argv)
    items = [it for p in a.items for it in read_jsonl(p)]
    replay = [r for p in a.replay for r in read_jsonl(p)]
    rows, man = build(items, a.k_dist, a.k_single, a.k_open, a.seed, a.system, replay,
                      allow_splits=["train", *a.allow_split])
    text = dumps_rows(rows)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    man["out"] = a.out
    man["sha256"] = sha256_text(text)
    man["inputs"] = [{"path": p, "sha256": sha256_file(p)} for p in a.items]
    man["replay_inputs"] = [{"path": p, "sha256": sha256_file(p)} for p in a.replay]
    mpath = a.manifest or (a.out[:-6] if a.out.endswith(".jsonl") else a.out) + ".manifest.json"
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(man, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: man[k] for k in ("n_items", "n_rows", "rows_by_kind", "sha256")}, indent=1), file=sys.stderr)
    print(f"manifest: {mpath}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
