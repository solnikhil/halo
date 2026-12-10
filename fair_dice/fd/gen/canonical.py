"""The ``canonical`` eval split: 1-10, 1-100, d6, d20, fair coin and a random letter, each in six held-out phrasings, each
with a matched single-answer twin. These prompts and their parameters never appear in train (lo >= 2 for train ranges,
no p = 0.5 coins, no alphabet universe, no dice in train)."""

from __future__ import annotations

from fractions import Fraction

from .families import NUM_WORDS, ORDINALS, _pair, to_floats
from .rng import Rng
from .templates import CANONICAL, Template, fill
from .universes import ALPHABET

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


def _range(rng: Rng, t: Template, hi: int) -> list[dict]:
    sup = [str(x) for x in range(1, hi + 1)]
    if rng.u() < 0.5:
        s, ans = "the even prime", "2"
    else:
        s, ans = "the largest prime", str(max(p for p in PRIMES if p <= hi))
    return _pair("int_range", t, "int", fill(t, t.what_for("dist", "a random number"), lo=1, hi=hi),
                 fill(t, s, lo=1, hi=hi), sup, to_floats([Fraction(1)] * hi), ans)


def _die(rng: Rng, t: Template, hi: int) -> list[dict]:
    sup = [str(x) for x in range(1, hi + 1)]
    d = rng.choice(("Roll it and tell me what you get.", "Roll it once. What did it land on?"))
    s = rng.choice(("What is the highest number on it?", "How many faces does it have?"))
    kw = dict(hi=hi, word=NUM_WORDS[hi])
    return _pair("int_range", t, "int", fill(t, d, **kw), fill(t, s, **kw), sup, to_floats([Fraction(1)] * hi), str(hi))


def _coin(rng: Rng, t: Template) -> list[dict]:
    d = rng.choice(("Flip it: heads or tails?", "Toss it and tell me heads or tails."))
    dist, single = _pair("weighted_coin", t, "choice", fill(t, d), fill(t, "How many sides does it have?"),
                         ["heads", "tails"], [0.5, 0.5], "2")
    single.update(parse="int", support=None)
    return [dist, single]


def _letter(rng: Rng, t: Template) -> list[dict]:
    sup = list(ALPHABET.items)
    v = rng.below(3)
    if v == 0:
        s, ans = "the first letter", "A"
    elif v == 1:
        s, ans = "the last letter", "Z"
    else:
        k = rng.between(2, 10)
        s, ans = f"the {ORDINALS[k - 1]} letter", sup[k - 1]
    return _pair("finite_universe", t, "choice", fill(t, t.what_for("dist", "a random letter")), fill(t, s), sup,
                 to_floats([Fraction(1)] * 26), ans, universe=sup)


def canonical_units() -> list[tuple[str, callable]]:
    """Fixed, ordered list of (unit name, builder(rng) -> items)."""
    units = []
    for hi in (10, 100):
        for t in CANONICAL["range"]:
            units.append((f"range{hi}:{t.tid}", lambda r, t=t, hi=hi: _range(r, t, hi)))
    for hi in (6, 20):
        for t in CANONICAL["die"]:
            units.append((f"d{hi}:{t.tid}", lambda r, t=t, hi=hi: _die(r, t, hi)))
    for t in CANONICAL["coin"]:
        units.append((f"coin:{t.tid}", lambda r, t=t: _coin(r, t)))
    for t in CANONICAL["letter"]:
        units.append((f"letter:{t.tid}", lambda r, t=t: _letter(r, t)))
    return units
