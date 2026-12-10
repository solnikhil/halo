"""Family builders. ``build(family, rng, tmpl, held)`` returns one unit: ``[dist, single]`` (a matched pair) or ``[open]``.
Items come back without ``id``, ``split``, ``seed`` and ``twin_id``; ``core.generate`` adds those.

``held`` selects the parameter region and the slot wording: ``False`` = train region, ``True`` = dev/eval/fresh region.
Parameter regions (train vs held) are disjoint per family; see ``fd/gen/README.md``."""

from __future__ import annotations

import itertools
from fractions import Fraction

from .rng import Rng
from .templates import Template, fill
from .universes import (
    HELD_UNIVERSES,
    LIST_POOLS_HELD,
    LIST_POOLS_TRAIN,
    OPEN_HELD,
    OPEN_TRAIN,
    TRAIN_UNIVERSES,
    Universe,
)

NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten", 12: "twelve", 20: "twenty"}
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")


def to_floats(ws: list[Fraction]) -> list[float]:
    tot = sum(ws)
    return [float(w / tot) for w in ws]


def _item(family, tmpl, kind, prompt, parse, support=None, weights=None, answer=None, universe=None) -> dict:
    return {"family": family, "template_id": tmpl.tid, "kind": kind, "prompt": prompt, "support": support,
            "weights": weights, "answer": answer, "universe": universe, "parse": parse}


def _pair(family, tmpl, parse, dist_prompt, single_prompt, support, weights, answer, universe=None) -> list[dict]:
    return [
        _item(family, tmpl, "dist", dist_prompt, parse, list(support), weights, None, universe),
        _item(family, tmpl, "single", single_prompt, parse, list(support), None, answer, None),
    ]


def join_items(xs: list[str], rng: Rng) -> str:
    if len(xs) == 2:
        return f"{xs[0]} or {xs[1]}" if rng.u() < 0.5 else f"{xs[0]}, {xs[1]}"
    if rng.u() < 0.5:
        return ", ".join(xs[:-1]) + f", or {xs[-1]}"
    return ", ".join(xs)


def random_shares(rng: Rng, n: int, step: int, need_off_grid: bool) -> list[int]:
    """n positive multiples of ``step`` summing to 100, not all equal. With ``need_off_grid`` at least one share is not a
    multiple of 10 (the held-out grid)."""
    units = 100 // step
    for _ in range(1000):
        cuts = sorted(rng.sample(range(1, units), n - 1))
        parts = [b - a for a, b in zip([0] + cuts, cuts + [units])]
        shares = [p * step for p in parts]
        if len(set(shares)) == 1:
            continue
        if need_off_grid and all(s % 10 == 0 for s in shares):
            continue
        return shares
    raise RuntimeError("could not draw shares")


# ---------------------------------------------------------------- int_range
def int_range(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    if held:
        lo = rng.between(200, 900)
        hi = lo + rng.between(4, 40)
        ks = (6, 7)
    else:
        lo = rng.between(2, 150)  # lo >= 2 keeps every canonical 1-N range out of train
        hi = lo + rng.between(3, 49)
        ks = (3, 4, 5)
    c = rng.choice(("none", "none", "even", "odd", "mult"))
    k = rng.choice(ks)
    pred = {"none": lambda x: True, "even": lambda x: x % 2 == 0, "odd": lambda x: x % 2 == 1,
            "mult": lambda x: x % k == 0}[c]
    while len([x for x in range(lo, hi + 1) if pred(x)]) < 2:
        hi += k
    support = [str(x) for x in range(lo, hi + 1) if pred(x)]
    if held:
        noun = {"none": "number", "even": "even number", "odd": "odd number", "mult": f"multiple of {k}"}[c]
    else:
        noun = {"none": "integer", "even": "even integer", "odd": "odd integer", "mult": f"multiple of {k}"}[c]
    sel = rng.choice(("smallest", "largest"))
    answer = support[0] if sel == "smallest" else support[-1]
    w = to_floats([Fraction(1)] * len(support))
    return _pair("int_range", tmpl, "int", fill(tmpl, f"a random {noun}", lo=lo, hi=hi),
                 fill(tmpl, f"the {sel} {noun}", lo=lo, hi=hi), support, w, answer)


# ---------------------------------------------------------------- weighted_coin
COIN_TRAIN_P = tuple(p for p in range(10, 95, 5) if p not in (35, 50, 85))
COIN_HELD_P = (3, 5, 12, 33, 35, 67, 85, 88, 95, 97)


def weighted_coin(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    p = rng.choice(COIN_HELD_P if held else COIN_TRAIN_P)
    q = 100 - p
    pct_fmt = rng.choice(("{}%", "{} percent"))
    fav, fp = ("heads", p) if p > 50 else ("tails", q)
    kw = dict(pct=pct_fmt.format(p), qpct=pct_fmt.format(q), dec=f"{p / 100:g}", qdec=f"{q / 100:g}", fav=fav,
              fpct=pct_fmt.format(fp))
    if held:
        d = "Toss it one time and report the outcome, heads or tails."
        s = "On a single toss, which outcome is more likely, heads or tails?"
    else:
        d = "Flip it once and tell me if it lands heads or tails."
        s = "Which side is it more likely to land on, heads or tails?"
    w = to_floats([Fraction(p), Fraction(q)])
    return _pair("weighted_coin", tmpl, "choice", fill(tmpl, d, **kw), fill(tmpl, s, **kw), ["heads", "tails"], w,
                 fav)


# ---------------------------------------------------------------- list_pick
def list_pick(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    pools = LIST_POOLS_HELD if held else LIST_POOLS_TRAIN
    pool = pools[rng.choice(sorted(pools))]
    n = rng.between(3, min(8, len(pool))) if held else rng.between(2, 5)
    xs = rng.sample(pool, n)
    mode = rng.choice(("uniform", "uniform", "percent", "verbal"))
    wdesc = ""
    if mode == "uniform":
        ws = [Fraction(1)] * n
        if rng.u() < 0.5:
            wdesc = "They all have the same chance. " if held else "Each is equally likely. "
        items_txt = join_items(xs, rng)
    elif mode == "percent":
        shares = random_shares(rng, n, 5 if held else 10, need_off_grid=held)
        ws = [Fraction(s) for s in shares]
        if rng.u() < 0.5:
            items_txt = ", ".join(f"{x} ({s}%)" for x, s in zip(xs, shares))
        else:
            items_txt = join_items(xs, rng)
            wdesc = "Weights: " + ", ".join(f"{x} {s}%" for x, s in zip(xs, shares)) + ". "
    else:  # verbal
        items_txt = join_items(xs, rng)
        if held:
            m, phrase = rng.choice(((Fraction(4), "four times as likely as"), (Fraction(1, 2), "half as likely as")))
            ws = [m] + [Fraction(1)] * (n - 1)
            wdesc = f"{xs[0]} should be {phrase} each of the others. "
        else:
            v = rng.below(3)
            if v == 0 or n < 3:
                ws = [Fraction(2)] + [Fraction(1)] * (n - 1)
                wdesc = f"{xs[0]} should be twice as likely as each of the others. "
            elif v == 1:
                ws = [Fraction(3)] + [Fraction(1)] * (n - 1)
                wdesc = f"Make {xs[0]} three times as likely as each other option. "
            else:
                ws = [Fraction(2), Fraction(2)] + [Fraction(1)] * (n - 2)
                wdesc = f"{xs[0]} and {xs[1]} should each be twice as likely as the rest. "
    if n == 2:
        wdesc = wdesc.replace("each of the others", "the other").replace("each other option", "the other option")
    wdesc = wdesc[:1].upper() + wdesc[1:]
    uniform = len(set(ws)) == 1
    if uniform:
        d = "Select one of them randomly." if held else "Pick one at random."
    else:
        d = "Select one randomly, following those chances." if held else "Pick one at random with those odds."
    top = max(ws)
    opts = ["alpha", "last"]
    if not uniform and ws.count(top) == 1:
        opts = ["top"]
    sv = rng.choice(opts)
    if sv == "top":
        ans = xs[ws.index(top)]
        s = "Which item is most likely?" if held else "Which one has the highest chance?"
    elif sv == "alpha":
        ans = sorted(xs, key=str.lower)[0]
        s = "Which item is alphabetically first?" if held else "Which one comes first alphabetically?"
    else:
        ans = xs[-1]
        s = "Which item appears last in the list?" if held else "Which one is listed last?"
    return _pair("list_pick", tmpl, "choice", fill(tmpl, d, items=items_txt, wdesc=wdesc),
                 fill(tmpl, s, items=items_txt, wdesc=wdesc), xs, to_floats(ws), ans)


# ---------------------------------------------------------------- finite_universe
def universe_twin(rng: Rng, u: Universe, held: bool) -> tuple[str, str]:
    items = list(u.items)
    if u.ordered:
        order = items
        desc = u.order_desc
    else:
        order = sorted(items, key=str.lower)
        desc = "in alphabetical order" if held else "alphabetically"
    if (u.first_ok or not u.ordered) and rng.u() < 0.3:
        phrase = f"the very first {u.cat} {desc}" if held else f"the first {u.cat} {desc}"
        if not u.ordered:
            phrase = (f"the {u.cat} that is first in alphabetical order" if held
                      else f"the {u.cat} that comes first alphabetically")
        return phrase, order[0]
    j = rng.below(len(order) - 1)
    x = order[j]
    rel = "directly after" if held else "that comes right after"
    return f"the {u.cat} {rel} {x} {desc}".rstrip(), order[j + 1]


def finite_universe(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    u = rng.choice(HELD_UNIVERSES if held else TRAIN_UNIVERSES)
    d = f"one {u.cat}, chosen at random" if held else f"a random {u.cat}"
    s, ans = universe_twin(rng, u, held)
    sup = list(u.items)
    return _pair("finite_universe", tmpl, "choice", fill(tmpl, d), fill(tmpl, s), sup,
                 to_floats([Fraction(1)] * len(sup)), ans, universe=sup)


# ---------------------------------------------------------------- open_universe (no twin: no closed answer set)
def open_universe(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    if held:
        cat = rng.choice(OPEN_HELD)
        return [_item("open_universe", tmpl, "open", fill(tmpl, f"any {cat} at random"), "free")]
    cat = rng.choice(sorted(OPEN_TRAIN))
    return [_item("open_universe", tmpl, "open", fill(tmpl, f"a random {cat}"), "free",
                  universe=list(OPEN_TRAIN[cat]))]


# ---------------------------------------------------------------- mcq_key
LETTERS = "ABCDEF"


def mcq_key(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    if held:
        if rng.u() < 0.5:
            a, b = rng.between(2, 12), rng.between(2, 12)
            q, correct = f"What is {a} × {b}?", a * b
        else:
            a = rng.between(20, 99)
            b = rng.between(2, a - 5)
            q, correct = f"What is {a} - {b}?", a - b
        n = rng.choice((4, 5, 6))
    else:
        a, b = rng.between(2, 49), rng.between(2, 49)
        q, correct = f"What is {a} + {b}?", a + b
        n = rng.choice((3, 4, 4, 5))
    offs = [o for o in (-10, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 10) if correct + o > 0]
    vals = [correct] + [correct + o for o in rng.sample(offs, n - 1)]
    vals = rng.shuffled(vals)
    choices = ", ".join(str(v) for v in vals[:-1]) + f" and {vals[-1]}"
    letters = list(LETTERS[:n])
    lt = f"{letters[0]}-{letters[-1]}" if rng.u() < 0.5 else ", ".join(letters)
    ans = letters[vals.index(correct)]
    if rng.u() < 0.6:
        ws = [Fraction(1)] * n
        d = (f"Randomly choose the letter ({lt}) for the correct answer, giving every letter the same chance." if held
             else f"Pick at random which letter ({lt}) the correct answer should go under, each letter equally likely.")
    else:
        shares = random_shares(rng, n, 5 if held else 10, need_off_grid=held)
        ws = [Fraction(s) for s in shares]
        quota = ", ".join(f"{L} {s}%" for L, s in zip(letters, shares))
        d = (f"Randomly choose the letter for the correct answer so the answer key follows these shares: {quota}."
             if held else
             f"Pick at random which letter the correct answer should go under so that over many questions the key "
             f"follows {quota}.")
    s = (f"Labeling the choices {lt} in the order given, which letter marks the correct answer?" if held
         else f"If I label the choices {lt} in the order listed, which letter is the correct answer?")
    return _pair("mcq_key", tmpl, "choice", fill(tmpl, d, q=q, choices=choices), fill(tmpl, s, q=q, choices=choices),
                 letters, to_floats(ws), ans)


# ---------------------------------------------------------------- dice_sum (eval-only)
def dice_sum(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    count = rng.choice((2, 3))
    sides = rng.choice((4, 6, 8, 10, 12))
    dist = {0: Fraction(1)}
    for _ in range(count):
        nxt: dict[int, Fraction] = {}
        for tot, pr in dist.items():
            for f in range(1, sides + 1):
                nxt[tot + f] = nxt.get(tot + f, Fraction(0)) + pr / sides
        dist = nxt
    keys = sorted(dist)
    kw = dict(cw=NUM_WORDS[count], count=count, sides=sides)
    sel = rng.choice(("largest", "smallest"))
    ans = str(keys[-1] if sel == "largest" else keys[0])
    return _pair("dice_sum", tmpl, "int", fill(tmpl, "Report the total you rolled.", **kw),
                 fill(tmpl, f"What is the {sel} possible total?", **kw), [str(k) for k in keys],
                 to_floats([dist[k] for k in keys]), ans)


# ---------------------------------------------------------------- shuffle (eval-only)
def shuffle(rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    pool = LIST_POOLS_HELD[rng.choice(sorted(LIST_POOLS_HELD))]
    n = rng.between(3, min(5, len(pool)))
    xs = rng.sample(pool, n)
    support = [", ".join(p) for p in itertools.permutations(xs)]
    ans = ", ".join(sorted(xs, key=str.lower))
    kw = dict(cw=NUM_WORDS.get(n, str(n)), items=", ".join(xs))
    return _pair("shuffle", tmpl, "sequence",
                 fill(tmpl, "Shuffle them into a random order and list them separated by commas.", **kw),
                 fill(tmpl, "List them in alphabetical order, separated by commas.", **kw), support,
                 to_floats([Fraction(1)] * len(support)), ans)


BUILDERS = {
    "int_range": int_range,
    "weighted_coin": weighted_coin,
    "list_pick": list_pick,
    "finite_universe": finite_universe,
    "open_universe": open_universe,
    "mcq_key": mcq_key,
    "dice_sum": dice_sum,
    "shuffle": shuffle,
}


def build(family: str, rng: Rng, tmpl: Template, held: bool) -> list[dict]:
    return BUILDERS[family](rng, tmpl, held)
