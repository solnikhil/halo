"""Split-level generation. ``generate(split, seed, n)`` is deterministic and prefix-stable: item ``i`` depends only on
``(split, seed + i)`` and on the prompts already accepted before it (in-split dedup), never on ``n``.

``n`` counts base units. A unit is a dist item plus its single-answer twin (two lines) or one open item, so a file holds
between ``n`` and ``2n`` lines. Families rotate round-robin so every family gets an equal share of units."""

from __future__ import annotations

import io
import json

from ..checks.text import tokens
from ..schema import Item, validate
from .canonical import canonical_units
from .families import build
from .rng import Rng, resolve_seed
from .templates import TEMPLATES

TRAIN_FAMILIES = ("int_range", "weighted_coin", "list_pick", "finite_universe", "open_universe", "mcq_key")
EVAL_ONLY_FAMILIES = ("dice_sum", "shuffle")
HELD_FAMILIES = TRAIN_FAMILIES + EVAL_ONLY_FAMILIES

SPLIT_FAMILIES = {"train": TRAIN_FAMILIES, "dev": HELD_FAMILIES, "eval": HELD_FAMILIES, "fresh": HELD_FAMILIES}
SPLIT_POOLS = {"train": ("train",), "dev": ("dev",), "eval": ("eval",), "fresh": ("dev", "eval")}
MAX_TRIES = 40
GEN_VERSION = "fd1"


def _key(prompt: str) -> str:
    """In-split dedup key: case, punctuation and whitespace folded, numbers kept (masking them would leave only a few
    distinct int_range / coin prompts per template)."""
    return " ".join(tokens(prompt, mask_numbers=False))


def _templates(family: str, split: str):
    out = []
    for pool in SPLIT_POOLS[split]:
        out.extend(TEMPLATES[family].get(pool, []))
    return out


def _finish(split: str, seed: int, fam: str, unit: list[dict]) -> list[dict]:
    items = []
    tags = ("d", "s") if len(unit) == 2 else ("o",)
    for tag, it in zip(tags, unit):
        d = {"id": f"{split}-{fam}-{seed}-{tag}", "split": split, "seed": seed, **it, "twin_id": None}
        items.append(d)
    if len(items) == 2:
        items[0]["twin_id"], items[1]["twin_id"] = items[1]["id"], items[0]["id"]
    # fixed key order = schema order
    return [validate(Item.from_dict(d).to_dict()) for d in items]


def generate(split: str, seed: int, n: int) -> list[dict]:
    if n < 0:
        raise ValueError("n must be >= 0")
    if split == "canonical":
        return _canonical(seed, n)
    if split not in SPLIT_FAMILIES:
        raise ValueError(f"unknown split {split!r}")
    base = resolve_seed(split, seed, n)
    fams = SPLIT_FAMILIES[split]
    held = split != "train"
    seen: set[str] = set()
    out: list[dict] = []
    active = list(fams)  # families with unseen prompts left; small families (coins, universes) run out first
    j = 0
    for i in range(n):
        s = base + i
        unit = None
        while active and unit is None:
            fam = active[j % len(active)]
            rng = Rng(f"{GEN_VERSION}|{split}|{fam}|{s}")
            tmpls = _templates(fam, split)
            for a in range(MAX_TRIES):
                r = rng.child(f"try{a}")
                cand = build(fam, r, r.choice(tmpls), held)
                keys = [_key(it["prompt"]) for it in cand]
                if not any(k in seen for k in keys) and len(set(keys)) == len(keys):
                    unit = (fam, cand)
                    break
            if unit is None:
                active.remove(fam)  # exhausted: its later slots go round-robin to the families still active
        j += 1
        if unit is None:
            raise RuntimeError(f"{split}: every family exhausted at unit {i}; lower n")
        seen.update(_key(it["prompt"]) for it in unit[1])
        out.extend(_finish(split, s, unit[0], unit[1]))
    return out


def _canonical(seed: int, n: int) -> list[dict]:
    base = resolve_seed("canonical", seed, 1)
    out = []
    for i, (name, fn) in enumerate(canonical_units()[:n]):
        unit = fn(Rng(f"{GEN_VERSION}|canonical|{name}|{base}"))
        out.extend(_finish("canonical", base + i, unit[0]["family"], unit))
    return out


def dumps(items: list[dict]) -> str:
    buf = io.StringIO()
    for it in items:
        buf.write(json.dumps(it, ensure_ascii=False))
        buf.write("\n")
    return buf.getvalue()


def write_jsonl(items: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps(items))
