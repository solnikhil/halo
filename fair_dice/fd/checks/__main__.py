"""CLI: ``python -m fd.checks --train train.jsonl --held dev.jsonl eval.jsonl fresh.jsonl canonical.jsonl
[--threshold 0.5] [--out report.json]``. Exit code 0 on PASS, 1 on FAIL. Prints a summary; the full per-item report
(every held item's max similarity and nearest train prompt) goes to ``--out``."""

from __future__ import annotations

import argparse
import json
import sys

from ..schema import read_jsonl
from .contamination import DEFAULT_THRESHOLD, check


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fd.checks", description="train vs held-out contamination check")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--held", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    train = [it for p in a.train for it in read_jsonl(p)]
    held = [it for p in a.held for it in read_jsonl(p)]
    rep = check(train, held, a.threshold)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False)
    short = {k: v for k, v in rep.items() if k not in ("per_item",)}
    print(json.dumps(short, indent=1, ensure_ascii=False))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
