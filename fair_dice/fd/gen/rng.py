"""Byte-stable seeded RNG and seed blocks, copied from the first entry's ``cy/common.py``.

Only ``random.random()`` is used (its stream is stable across CPython versions), never ``randrange``/``choice``/``shuffle``.
String seeds go through sha512, so ``Rng(key)`` is stable across versions and platforms."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")

# Disjoint seed blocks. ``fresh`` is anything >= 3e9 (judges choose). ``canonical`` sits just above the eval block.
SEED_RANGES: dict[str, tuple[int, int | None]] = {
    "train": (0, 10**9),
    "dev": (10**9, 11 * 10**8),
    "eval": (2 * 10**9, 2 * 10**9 + 10**5),
    "canonical": (2 * 10**9 + 10**5, 2 * 10**9 + 2 * 10**5),
    "fresh": (3 * 10**9, None),
}


def split_of_seed(seed: int) -> str | None:
    for name, (lo, hi) in SEED_RANGES.items():
        if seed >= lo and (hi is None or seed < hi):
            return name
    return None


def resolve_seed(split: str, seed: int, n: int = 1) -> int:
    """Map a user seed into the split's block. A seed below the block start is read as an offset into the block, so
    ``--split fresh --seed 1`` means 3e9 + 1. Raises if items ``seed .. seed+n-1`` would leave the block."""
    lo, hi = SEED_RANGES[split]
    if seed < 0:
        raise ValueError("seed must be >= 0")
    s = seed if seed >= lo else lo + seed
    if split_of_seed(s) != split or (hi is not None and s + max(n, 1) - 1 >= hi):
        raise ValueError(f"seed {seed} (resolved {s}) with n={n} does not fit the {split} seed block {SEED_RANGES[split]}")
    return s


class Rng:
    """Deterministic stream named by a string key. ``child(label)`` gives an independent stream, so adding a draw to one
    concern never shifts another."""

    def __init__(self, key: str):
        self.key = key
        self._r = random.Random(key)

    def child(self, label: str) -> "Rng":
        return Rng(f"{self.key}|{label}")

    def u(self) -> float:
        return self._r.random()

    def below(self, n: int) -> int:
        if n <= 0:
            raise ValueError("below(n) needs n >= 1")
        return min(n - 1, int(self._r.random() * n))

    def between(self, lo: int, hi: int) -> int:
        """Inclusive integer in [lo, hi]."""
        return lo + self.below(hi - lo + 1)

    def choice(self, seq: Sequence[T]) -> T:
        return seq[self.below(len(seq))]

    def sample(self, seq: Sequence[T], k: int) -> list[T]:
        pool = list(seq)
        out = []
        for _ in range(k):
            out.append(pool.pop(self.below(len(pool))))
        return out

    def shuffled(self, seq: Sequence[T]) -> list[T]:
        return self.sample(seq, len(seq))
