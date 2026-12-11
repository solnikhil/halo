"""Item schema (docs/ideas/BUILD_SPEC.md, "Item schema"). One JSON object per line.

Every key is always written, in the order below; keys that do not apply to an item are ``null``. Stdlib only, so the eval
agent can copy this file as is.

- ``dist``: a stated or implied finite distribution; ``support`` and ``weights`` (same length, sum to 1) are required.
- ``single``: one right answer in ``answer``; ``support`` lists the valid-looking answer forms (the support of its dist twin),
  so an eval can tell a wrong-but-valid answer (false randomisation) from an invalid one.
- ``open``: open universe (names, cities); no target weights. ``universe`` is the pool used for training targets on train
  items and empty on held-out items.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from typing import Any

SPLITS = ("train", "dev", "eval", "fresh", "canonical")
KINDS = ("dist", "single", "open")
PARSES = ("int", "choice", "sequence", "free")
FAMILIES = (
    "int_range",
    "weighted_coin",
    "list_pick",
    "dice_sum",
    "finite_universe",
    "open_universe",
    "shuffle",
    "mcq_key",
    "open_ended",
)
WEIGHT_TOL = 1e-9


class SchemaError(ValueError):
    pass


@dataclass
class Item:
    id: str
    split: str
    seed: int
    family: str
    template_id: str
    kind: str
    prompt: str
    support: list[str] | None = None
    weights: list[float] | None = None
    answer: str | None = None
    universe: list[str] | None = None
    parse: str = "free"
    twin_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(", ", ": "))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Item":
        names = {f.name for f in fields(cls)}
        extra = set(d) - names
        if extra:
            raise SchemaError(f"unknown keys {sorted(extra)}")
        return cls(**d)

    def validate(self) -> "Item":
        validate(self.to_dict())
        return self


def validate(d: dict[str, Any]) -> dict[str, Any]:
    """Raise ``SchemaError`` on the first problem; return ``d`` unchanged when valid."""

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise SchemaError(f"{d.get('id', '?')}: {msg}")

    for k in ("id", "split", "family", "template_id", "kind", "prompt", "parse"):
        need(isinstance(d.get(k), str) and d[k] != "", f"{k} must be a non-empty string")
    need(isinstance(d.get("seed"), int) and not isinstance(d["seed"], bool), "seed must be an int")
    need(d["split"] in SPLITS, f"split {d['split']!r} not in {SPLITS}")
    need(d["family"] in FAMILIES, f"family {d['family']!r} not in {FAMILIES}")
    need(d["kind"] in KINDS, f"kind {d['kind']!r} not in {KINDS}")
    need(d["parse"] in PARSES, f"parse {d['parse']!r} not in {PARSES}")
    tw = d.get("twin_id")
    need(tw is None or (isinstance(tw, str) and tw != "" and tw != d["id"]), "twin_id must be null or another item's id")

    sup, w, ans, uni = d.get("support"), d.get("weights"), d.get("answer"), d.get("universe")
    if sup is not None:
        need(isinstance(sup, list) and all(isinstance(s, str) and s for s in sup), "support must be a list of strings")
        need(len(set(sup)) == len(sup), "support has duplicates")
    if uni is not None:
        need(isinstance(uni, list) and all(isinstance(s, str) and s for s in uni), "universe must be a list of strings")

    if d["kind"] == "dist":
        need(bool(sup) and len(sup) >= 2, "dist needs a support of >= 2 outcomes")
        need(isinstance(w, list) and len(w) == len(sup), "dist needs weights aligned with support")
        need(all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 and math.isfinite(x) for x in w),
             "weights must be positive finite numbers")
        need(abs(math.fsum(w) - 1.0) <= WEIGHT_TOL, f"weights sum to {math.fsum(w)!r}, not 1")
        need(ans is None, "dist items carry no answer")
    elif d["kind"] == "single":
        need(isinstance(ans, str) and ans != "", "single needs an answer")
        need(w is None, "single items carry no weights")
        if sup:
            need(ans in sup, "answer must be one of the listed support forms")
    else:  # open
        need(w is None and ans is None, "open items carry no weights or answer")
    return d


def read_jsonl(path: str) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out
