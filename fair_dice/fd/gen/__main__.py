"""CLI: ``python -m fd.gen --split {train,dev,eval,fresh,canonical} --seed S --n N --out file.jsonl``

Run from ``fair_dice/`` (or put it on PYTHONPATH). A seed below the split's seed block is read as an offset into it, so
``--split fresh --seed 7`` uses seeds from 3e9 + 7. ``--n`` counts units (a dist item plus its twin, or one open item);
for ``canonical`` the split is fixed (36 units) and ``--n`` only caps it."""

from __future__ import annotations

import argparse
import collections
import hashlib
import sys

from .core import dumps, generate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fd.gen", description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["train", "dev", "eval", "fresh", "canonical"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--n", required=True, type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = generate(a.split, a.seed, a.n)
    text = dumps(items)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    c = collections.Counter((it["family"], it["kind"]) for it in items)
    print(f"wrote {len(items)} items to {a.out} sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}",
          file=sys.stderr)
    for (fam, kind), k in sorted(c.items()):
        print(f"  {fam:16s} {kind:6s} {k}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
