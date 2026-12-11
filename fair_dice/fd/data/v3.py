"""Round-4 training sets: the released v2coin rows plus open-ended rows (fd/data/opengen.py targets, judge-filtered).

- ``train_v3.jsonl``  = v2coin + every open-ended target the judge scored >= 6 (up to 16 distinct answers per prompt)
- ``train_v3h.jsonl`` = v2coin + the first 8 such targets per prompt (half the open-ended weight)
- ``train_v3q.jsonl`` = v2coin + only targets scored >= 7 (stricter quality, fewer rows)

Prompts come from stage/open_train.jsonl by id (the targets file may hold an older spelling of the same prompt).

    python -m fd.data.v3 --stage stage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def norm(prompt: str, target: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt, "tool_calls": None},
                         {"role": "assistant", "content": target, "tool_calls": None}], "tools": None}


def write(path: Path, rows: list[dict], seed: str) -> str:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def kept(rec: dict, min_score: int, cap: int | None = None) -> list[str]:
    out = [t for t, s in zip(rec["targets"], rec["scores"]) if s is not None and s >= min_score]
    return out[:cap] if cap else out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage")
    a = ap.parse_args(argv)
    d = Path(a.stage)
    base = read(d / "train_v2coin.jsonl")
    prompts = {it["id"]: it["prompt"] for it in read(d / "open_train.jsonl")}
    recs = [r for f in ("open_targets_scored_a.jsonl", "open_targets_scored_b.jsonl") for r in read(d / f)]
    recs = sorted((r for r in recs if r["id"] in prompts), key=lambda r: r["id"])
    variants = {"train_v3.jsonl": (6, None), "train_v3h.jsonl": (6, 8), "train_v3q.jsonl": (7, None)}
    man = {"base_rows": len(base), "open_prompts": len(recs)}
    for name, (ms, cap) in variants.items():
        rows = [norm(prompts[r["id"]], t) for r in recs for t in (kept(r, ms, cap) if len(kept(r, ms)) >= 4 else [])]
        man[name] = {"min_score": ms, "cap": cap, "open_rows": len(rows), "rows": len(base) + len(rows),
                     "sha256": write(d / name, base + rows, name)}
    (d / "train_v3.manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
