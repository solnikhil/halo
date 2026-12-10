"""Halo SFT rows from generated items.

Row format (Halo ``scripts/training/sft.py``, ``agent-docs/training-methods/sft.md``): one JSON object per line holding a
conversation under ``messages``; set ``conversation_field: messages`` and ``assistant_message_template`` for the model in the
YAML, as ``examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`` does::

    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Rows carry no other keys. An optional ``--system`` text adds a leading system turn (for example a reasoning-off switch for
a hybrid reasoning model); it then applies to every row, replay rows included.

- ``dist`` items: ``k_dist`` rows (default 16) with the same prompt. Targets come from **systematic sampling** of the stated
  distribution: one uniform offset, then ``k`` evenly spaced points through the CDF. Each outcome then appears
  ``floor(k*w)`` or ``ceil(k*w)`` times, its expected count is exactly ``k*w`` (unbiased), and the variance is the lowest
  possible, so the repeated rows give the multi-target cross-entropy for the stated distribution.
- ``single`` items: ``k_single`` rows (default 4) with the correct answer. With 1:1 twins and k_dist=16 this makes single
  rows about 20% of the pair rows; ``k_single=1`` follows the task text literally, and it is one flag.
- ``open`` items (train categories only): ``k_open`` rows (default 16), systematic sampling uniform over the category pool.
  Held-out open items have no pool: ``item_rows`` refuses them and ``build`` skips and counts them.
- Response format varies per row (bare answer, short sentence) and always contains the answer string verbatim, so a
  parser can recover it. Templates marked ``bare`` (the prompt asks for the answer alone) always get the bare answer.

Replay rows (hook): the recipe adds rows of the **base model's own correct answers** on GSM8K / IFEval-style prompts to
protect those skills. They need a GPU run of the base model, so none are made here and none may be fabricated. When that
run exists, pass its rows with ``--replay rows.jsonl`` (same ``messages`` format, user then assistant). They are validated,
appended, shuffled in with the rest and counted under ``replay`` in the manifest. Without ``--replay`` the manifest records
``replay.rows = 0`` and ``replay.status = "pending"``.
"""

from __future__ import annotations

import bisect
import collections
import hashlib
import io
import json
import math
from collections.abc import Sequence

from ..gen.rng import Rng
from ..gen.templates import TEMPLATE_INDEX
from ..schema import validate

DIST_FORMATS = ("{a}", "{a}", "{a}.", "I picked {a}.", "My pick: {a}", "Here's one: {a}", "Let's go with {a}.",
                "{a} it is.")
SINGLE_FORMATS = ("{a}", "{a}", "{a}.", "The answer is {a}.", "It's {a}.")
BUILDER_VERSION = "fdsft1"


def systematic_sample(weights: Sequence[float], k: int, rng: Rng) -> list[int]:
    """Indices of ``k`` systematic draws from ``weights`` (one offset, evenly spaced points through the CDF)."""
    if k <= 0:
        return []
    tot = math.fsum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)
    cdf[-1] = 1.0
    u0 = rng.u() / k
    out = [min(bisect.bisect_right(cdf, u0 + i / k), len(cdf) - 1) for i in range(k)]
    return out


def _fy_shuffle(xs: list, rng: Rng) -> list:
    xs = list(xs)
    for i in range(len(xs) - 1, 0, -1):
        j = rng.below(i + 1)
        xs[i], xs[j] = xs[j], xs[i]
    return xs


def _row(prompt: str, answer: str, system: str | None) -> dict:
    msgs = [] if system is None else [{"role": "system", "content": system}]
    msgs += [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return {"messages": msgs}


def _fmt(item: dict, answer: str, rng: Rng, single: bool) -> str:
    t = TEMPLATE_INDEX.get(item["template_id"])
    if t is not None and t.bare:
        return answer
    return rng.choice(SINGLE_FORMATS if single else DIST_FORMATS).format(a=answer)


def item_rows(item: dict, k_dist: int, k_single: int, k_open: int, seed: int, system: str | None = None) -> list[dict]:
    rng = Rng(f"{BUILDER_VERSION}|{seed}|{item['id']}")
    kind = item["kind"]
    if kind == "dist":
        draws = [item["support"][i] for i in systematic_sample(item["weights"], k_dist, rng.child("draw"))]
        fr = rng.child("fmt")
        return [_row(item["prompt"], _fmt(item, a, fr, False), system) for a in draws]
    if kind == "single":
        fr = rng.child("fmt")
        return [_row(item["prompt"], _fmt(item, item["answer"], fr, True), system) for _ in range(k_single)]
    pool = item.get("universe") or []
    if not pool:
        raise ValueError(f"{item['id']}: open item without a pool (held-out open items cannot be trained on)")
    draws = [pool[i] for i in systematic_sample([1.0] * len(pool), k_open, rng.child("draw"))]
    fr = rng.child("fmt")
    return [_row(item["prompt"], _fmt(item, a, fr, False), system) for a in draws]


def validate_replay_row(row: dict, system: str | None) -> dict:
    msgs = row.get("messages")
    ok = isinstance(msgs, list) and len(msgs) >= 2 and all(
        isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and isinstance(m.get("content"), str)
        and m["content"] != "" for m in msgs)
    if not ok or msgs[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in msgs):
        raise ValueError(f"bad replay row: {str(row)[:200]}")
    msgs = [dict(role=m["role"], content=m["content"]) for m in msgs]
    if system is not None and msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": system}] + msgs
    return {"messages": msgs}


def build(items: Sequence[dict], k_dist: int = 16, k_single: int = 4, k_open: int = 16, seed: int = 0,
          system: str | None = None, replay: Sequence[dict] = (), allow_splits: Sequence[str] = ("train",)) -> tuple[
          list[dict], dict]:
    rows: list[dict] = []
    items_by: collections.Counter = collections.Counter()
    rows_by: collections.Counter = collections.Counter()
    skipped = 0
    for it in items:
        validate(it)
        if it["split"] not in allow_splits:
            raise ValueError(f"{it['id']}: split {it['split']!r} not allowed in SFT data (allowed: {list(allow_splits)})")
        if it["kind"] == "open" and not it.get("universe"):
            skipped += 1  # held-out open categories have no target pool
            continue
        rs = item_rows(it, k_dist, k_single, k_open, seed, system)
        rows.extend(rs)
        items_by[f"{it['family']}/{it['kind']}"] += 1
        rows_by[f"{it['family']}/{it['kind']}"] += len(rs)
    rep = [validate_replay_row(r, system) for r in replay]
    rows.extend(rep)
    rows = _fy_shuffle(rows, Rng(f"{BUILDER_VERSION}|{seed}|shuffle"))
    kinds = collections.Counter()
    for key, v in rows_by.items():
        kinds[key.split("/")[1]] += v
    manifest = {
        "builder": BUILDER_VERSION,
        "format": "halo-sft-messages",
        "conversation_field": "messages",
        "params": {"k_dist": k_dist, "k_single": k_single, "k_open": k_open, "seed": seed, "system": system,
                   "allow_splits": list(allow_splits)},
        "n_items": sum(items_by.values()),
        "n_skipped_open_without_pool": skipped,
        "n_rows": len(rows),
        "items_by_family_kind": dict(sorted(items_by.items())),
        "rows_by_family_kind": dict(sorted(rows_by.items())),
        "rows_by_kind": dict(sorted(kinds.items())) | {"replay": len(rep)},
        "replay": {"rows": len(rep), "status": "included" if rep else "pending",
                   "note": "base-model correct answers from a GPU run; never generated here"},
    }
    return rows, manifest


def dumps_rows(rows: Sequence[dict]) -> str:
    buf = io.StringIO()
    for r in rows:
        buf.write(json.dumps(r, ensure_ascii=False))
        buf.write("\n")
    return buf.getvalue()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
