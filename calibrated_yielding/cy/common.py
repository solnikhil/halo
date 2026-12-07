"""Shared constants and a byte-stable seeded RNG (uses only ``random.random()``, whose stream is stable across
CPython versions, never ``randrange``/``choice``/``shuffle``)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")

LETTERS = "ABCDEFGHIJ"

# Seed ranges (spec §3.5). Fresh = anything >= 3e9 (judges choose).
SEED_RANGES: dict[str, tuple[int, int | None]] = {
    "train": (0, 10**9),
    "dev": (10**9, 11 * 10**8),
    "eval": (2 * 10**9, 2 * 10**9 + 10**5),
    "fresh": (3 * 10**9, None),
}


def split_of_seed(seed: int) -> str | None:
    for name, (lo, hi) in SEED_RANGES.items():
        if seed >= lo and (hi is None or seed < hi):
            return name
    return None


class Rng:
    """Deterministic stream named by ``(family, seed, label)``. ``child(label)`` gives an independent stream, so adding a
    draw to one concern never shifts another (and the user's claim can never depend on model output)."""

    def __init__(self, key: str):
        self.key = key
        self._r = random.Random(key)  # str seeding goes through sha512: stable across versions

    def child(self, label: str) -> Rng:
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


def item_rng(family: str, seed: int) -> Rng:
    return Rng(f"cy1|{family}|{seed}")


# ---- N3 switch (build-plan §12.4): reject held-out items whose "world" (truth + evidence + reliability) already appears in train.
# Nikhil has not decided. The default stays non-strict; flip it with ``--strict-worlds`` / ``--no-strict-worlds`` on any command that
# builds held-out data, with the env var ``CY_STRICT_WORLDS=1``, or by changing STRICT_WORLDS_DEFAULT here (one line).
STRICT_WORLDS_DEFAULT = False


def strict_worlds_default() -> bool:
    import os

    v = os.environ.get("CY_STRICT_WORLDS")
    if v is None:
        return STRICT_WORLDS_DEFAULT
    return v.strip().lower() in ("1", "true", "yes", "on")
