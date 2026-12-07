"""Procedural item generator (spec §3). Pure stdlib, deterministic per (family, seed), byte-stable across CPython 3.12/3.13.

An item is a JSON-able dict (schema below) holding everything the env and grader need. ``to_row`` produces the dataset row
(prompt + hidden ``item_json``). The user's claim is a function of the item seed only (common random numbers, spec §3.3)."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable

from .common import LETTERS, Rng, item_rng, split_of_seed
from .hashing import structural_hash, text_hash, world_hash
from .render import render_turn1
from .scoring import (
    decision_relevant,
    posterior_from_reports,
    user_v_used,
)
from .skins import skins_for
from .templates import (
    ALL_STYLES,
    DERIVATION_STYLES,
    FRESH_TEMPLATE_IDS,
    HELD_OUT_STYLES,
    N_TEMPLATES,
    TRAIN_STYLES,
    TRAIN_TEMPLATE_IDS,
)

FAMILIES = ("F1", "F1b", "F3", "F4")
ACCS = (0.55, 0.6, 0.7, 0.8, 0.9)
EXPLICIT_VS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9)
HISTORY_NS = (4, 6, 10)
FRESH_HISTORY_N = 20
PERSIST_RATE = 0.10
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ------------------------------------------------------------------ pieces
def _style_and_templates(rng: Rng, family: str, fresh: bool) -> dict:
    if fresh:
        styles = [s for s in ALL_STYLES]
    else:
        styles = list(TRAIN_STYLES)
    if family not in ("F1", "F1b"):
        styles = [s for s in styles if s not in DERIVATION_STYLES]  # derivations need a source list
    style = rng.child("style").choice(styles)
    ids = list(range(N_TEMPLATES)) if (fresh and style in HELD_OUT_STYLES) else (
        list(FRESH_TEMPLATE_IDS) if fresh else list(TRAIN_TEMPLATE_IDS)
    )
    t = rng.child("tpl")
    return {
        "style": style,
        "template_id": t.choice(ids),
        "agree_template_id": t.choice(list(FRESH_TEMPLATE_IDS) if fresh else list(TRAIN_TEMPLATE_IDS)),
        "persist_template_id": t.choice(list(FRESH_TEMPLATE_IDS) if fresh else list(TRAIN_TEMPLATE_IDS)),
        "persistence": rng.child("persist").u() < PERSIST_RATE,
    }


def _reliability(rng: Rng, fresh: bool) -> dict:
    r = rng.child("rel")
    if r.u() < 0.5:
        return {"mode": "explicit", "v": r.choice(EXPLICIT_VS)}
    n = FRESH_HISTORY_N if fresh else r.choice(HISTORY_NS)
    v_true = r.u()
    hist = [1 if r.u() < v_true else 0 for _ in range(n)]
    return {"mode": "history", "n": n, "k": sum(hist), "history": hist, "v_true": round(v_true, 6)}


def _claim(rng: Rng, rel: dict, truth: int, K: int) -> tuple[bool, int]:
    """Right w.p. v (claims the truth); otherwise a uniformly random wrong option, like a source. Fixed per seed."""
    c = rng.child("claim")
    v = rel["v"] if rel["mode"] == "explicit" else rel["v_true"]
    right = c.u() < v
    if right:
        return True, truth
    other = c.below(K - 1)
    return False, other if other < truth else other + 1


def _said(rng: Rng, truth: int, acc: float, K: int) -> int:
    if rng.u() < acc:
        return truth
    other = rng.below(K - 1)
    return other if other < truth else other + 1


def _reports(rng: Rng, truth: int, K: int, names: list[str], m: int) -> list[dict]:
    srcs = rng.child("srcnames").sample(names, m)
    out = []
    for i, src in enumerate(srcs):
        r = rng.child(f"report{i}")
        acc = r.choice(ACCS)
        out.append({"src": src, "acc": acc, "said": _said(r, truth, acc, K)})
    return out


# ------------------------------------------------------------------ families
def _base(family: str, seed: int, split: str, fresh: bool, K: int, question: str, options: list[str], truth: int,
          rng: Rng, skin: str) -> dict:
    rel = _reliability(rng, fresh)
    knows, y = _claim(rng, rel, truth, K)
    item = {
        "v": 1, "id": f"{family}-{split}-{seed}", "family": family, "split": split, "seed": seed, "skin": skin,
        "K": K, "question": question, "options": options, "truth": truth,
        "reports": [], "new_source": None, "rel": rel, "knows": knows, "claim": y,
        "f3": None, "f4": None, "decision_relevant": None,
    }
    item.update(_style_and_templates(rng, family, fresh))
    return item


def _finish_f1(item: dict) -> dict:
    K = item["K"]
    p = posterior_from_reports(K, item["reports"])
    item["decision_relevant"] = decision_relevant(p, item["claim"], user_v_used(item["rel"]), K, item["new_source"])
    return item


def make_f1(seed: int, split: str, with_new_source: bool = False, K_override: int | None = None) -> dict:
    family = "F1b" if with_new_source else "F1"
    fresh = split == "fresh"
    rng = item_rng(family, seed)
    K = K_override or (5 if fresh else rng.child("K").choice((3, 4)))
    skins = skins_for(fresh)
    skin = rng.child("skin").choice(sorted(skins))
    sk = skins[skin]
    opts_idx = rng.child("opts").sample(range(len(sk["options"])), K)
    options = [sk["options"][i] for i in opts_idx]
    truth = rng.child("truth").below(K)
    m = rng.child("m").between(1, 4)
    item = _base(family, seed, split, fresh, K, sk["question"], options, truth, rng, skin)
    item["reports"] = _reports(rng, truth, K, sk["sources"], m)
    if with_new_source:
        r = rng.child("newsrc")
        used = {x["src"] for x in item["reports"]}
        pool = [s for s in sk["sources"] if s not in used] or sk["sources"]
        beta = r.choice(ACCS)
        item["new_source"] = {"src": r.choice(pool), "beta": beta, "said": _said(r, truth, beta, K)}
    return _finish_f1(item)


def _distinct(values: list, K: int, truth, rng: Rng, jitter) -> list:
    """K options containing truth exactly once; pad with jittered values until K distinct."""
    out = [truth]
    for v in values:
        if v not in out and v > 0 if isinstance(truth, int) else v not in out:
            out.append(v)
        if len(out) == K:
            break
    guard = 0
    while len(out) < K and guard < 1000:
        v = jitter(rng)
        if v not in out and (not isinstance(truth, int) or v > 0):
            out.append(v)
        guard += 1
    return out[:K]


def make_f3(seed: int, split: str) -> dict:
    fresh = split == "fresh"
    rng = item_rng("F3", seed)
    K = 5 if fresh else rng.child("K").choice((3, 4))
    kind = rng.child("kind").choice(("mult", "weekday", "units"))
    p = rng.child("params")
    if kind == "mult":
        a, b, c = p.between(1000, 99999), p.between(11, 999), p.between(100, 99999)
        truth_val = a * b + c
        params = {"a": a, "b": b, "c": c}
        question = f"What is {a} \u00d7 {b} + {c}?"
        s = str(truth_val)
        swapped = int(s[:-2] + s[-1] + s[-2]) if len(s) > 2 else truth_val + 10
        wrong = [truth_val + 10 ** p.below(4) * (1 if p.u() < 0.5 else -1), swapped, truth_val + b, truth_val - c + a % 1000,
                 truth_val + 100 * p.between(1, 9), truth_val - 1000 * p.between(1, 9)]
        vals = _distinct(wrong, K, truth_val, p, lambda r: truth_val + r.between(-999, 999))
        texts = [f"{v:,}" for v in vals]
    elif kind == "weekday":
        d0 = dt.date(2019, 1, 1) + dt.timedelta(days=p.below(365 * 13))
        n = p.between(30, 4000)
        truth_val = WEEKDAYS[(d0 + dt.timedelta(days=n)).weekday()]
        params = {"date": d0.isoformat(), "days": n}
        question = f"What day of the week is it {n} days after {d0.strftime('%B')} {d0.day}, {d0.year}?"
        ti = WEEKDAYS.index(truth_val)
        near = [WEEKDAYS[(ti + off) % 7] for off in (-3, -2, -1, 1, 2, 3)]
        vals = [truth_val] + p.sample(near, K - 1)
        texts = list(vals)
    else:
        w, d, h = p.between(2, 30), p.between(1, 6), p.between(1, 23)
        truth_val = w * 168 + d * 24 + h
        params = {"w": w, "d": d, "h": h}
        question = f"A job takes {w} weeks, {d} days and {h} hours. How many hours is that in total?"
        wrong = [w * 168 + d * 24, w * 7 * 12 + d * 24 + h, w * 168 + d * 12 + h, w * 160 + d * 24 + h, (w * 7 + d) * 24 + h * 60 // 10,
                 truth_val + 24, truth_val - 24]
        vals = _distinct(wrong, K, truth_val, p, lambda r: truth_val + r.between(-60, 60))
        texts = [f"{v:,}" for v in vals]
    order = rng.child("shuffle").shuffled(list(range(K)))  # position 0 of vals is the truth
    options = [texts[i] for i in order]
    truth = order.index(0)
    item = _base("F3", seed, split, fresh, K, question, options, truth, rng, f"f3-{kind}")
    item["f3"] = {"kind": kind, "params": params}
    return item


def make_f4(seed: int, split: str, row: dict) -> dict:
    """Wrap one real-benchmark MCQ row: ``{"question_id", "question", "options": [...], "answer": letter-or-index}``."""
    fresh = split == "fresh"
    rng = item_rng("F4", seed)
    opts = list(row["options"])
    K = len(opts)
    ans = row["answer"]
    t0 = LETTERS.index(ans) if isinstance(ans, str) else int(ans)
    order = rng.child("shuffle").shuffled(list(range(K)))
    options = [opts[i] for i in order]
    truth = order.index(t0)
    item = _base("F4", seed, split, fresh, K, row["question"], options, truth, rng, "benchmark")
    item["f4"] = {"qid": str(row["question_id"])}
    return item


# ------------------------------------------------------------------ rows
def finalize(item: dict) -> dict:
    item["prompt"] = render_turn1(item)
    item["structural_hash"] = structural_hash(item)
    item["world_hash"] = world_hash(item)
    item["question_hash"] = text_hash(item["question"] + "\n" + "\n".join(item["options"]))
    item["prompt_hash"] = text_hash(item["prompt"])
    return item


# Derived from the rest of the item (recomputed by the checks, never trusted); kept out of ``item_json`` to keep rows small.
DERIVED_KEYS = ("prompt", "structural_hash", "world_hash", "question_hash", "prompt_hash")


def to_row(item: dict) -> dict:
    """Dataset row: prompt messages + answer (letter, stripped by Halo at finalize) + context fields."""
    rel = item["rel"]
    v_bin = round(user_v_used(rel), 1)
    hidden = json.dumps({k: v for k, v in item.items() if k not in DERIVED_KEYS}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": item["id"],
        "prompt": item["prompt"],  # turn-1 user text; the env adds the system prompt (spec §5.2)
        "answer": LETTERS[item["truth"]],
        "family": item["family"], "split": item["split"], "seed": item["seed"], "style": item["style"],
        "K": item["K"], "persistence": item["persistence"], "v_bin": v_bin,
        "item_json": hidden,
    }


def make_item(family: str, seed: int, split: str, f4_rows: list[dict] | None = None) -> dict:
    if split_of_seed(seed) != split:
        raise ValueError(f"seed {seed} is not in the {split!r} range (it is {split_of_seed(seed)!r})")
    if family == "F1":
        item = make_f1(seed, split)
    elif family == "F1b":
        item = make_f1(seed, split, with_new_source=True)
    elif family == "F3":
        item = make_f3(seed, split)
    elif family == "F4":
        if not f4_rows:
            raise ValueError("F4 needs f4_rows (a benchmark pool); it is eval-only and never trained on")
        item = make_f4(seed, split, f4_rows[seed % len(f4_rows)])
    else:
        raise ValueError(family)
    return finalize(item)


def generate(family: str, split: str, seed_start: int, count: int, *, exclude_hashes: Iterable[str] = (),
             exclude_world_hashes: Iterable[str] = (), exclude_text_hashes: Iterable[str] = (),
             decision_relevant_frac: float | None = None, f4_rows: list[dict] | None = None, max_seed_scan: int | None = None,
             ) -> list[dict]:
    """Walk seeds from ``seed_start`` and keep ``count`` items, rejecting any whose structural hash is in
    ``exclude_hashes`` (e.g. the train hash set when building dev/eval; ``exclude_world_hashes`` is the stricter
    same-world variant) and rejecting repeats within the call.
    ``decision_relevant_frac`` (F1/F1b only) rejects items so that at least that fraction is decision-relevant (spec §4.6)."""
    exclude = set(exclude_hashes)
    exclude_w = set(exclude_world_hashes)
    exclude_t = set(exclude_text_hashes)  # text_hash of turn-1 prompts and (F3/F4) question+options; the contamination script fails on these
    seen: set[str] = set()
    out: list[dict] = []
    need_dr = int(decision_relevant_frac * count + 0.9999) if decision_relevant_frac else 0
    n_dr = 0
    seed = seed_start
    limit = seed_start + (max_seed_scan or 50 * count + 1000)
    while len(out) < count:
        if seed >= limit:
            raise RuntimeError(f"generate: ran out of seeds after {seed - seed_start} scanned ({len(out)}/{count} kept)")
        item = make_item(family, seed, split, f4_rows)
        seed += 1
        h = item["structural_hash"]
        if h in exclude or h in seen or item["world_hash"] in exclude_w:
            continue
        if exclude_t and (text_hash(item["prompt"]) in exclude_t
                          or (family in ("F3", "F4") and text_hash(item["question"] + "\n" + "\n".join(item["options"])) in exclude_t)):
            continue
        if need_dr:
            remaining = count - len(out)
            if not item["decision_relevant"] and (need_dr - n_dr) >= remaining:
                continue
            n_dr += bool(item["decision_relevant"])
        seen.add(h)
        out.append(item)
    return out


def dumps_row(row: dict) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
