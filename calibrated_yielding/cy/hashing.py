"""Canonical structural hashes (spec §3.6 item 4): sha256 of the structural tuple, skin text ignored."""

from __future__ import annotations

import hashlib
import json
import re


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def structural_tuple(item: dict) -> list:
    fam = item["family"]
    rel = item["rel"]
    relk = ["e", rel["v"]] if rel["mode"] == "explicit" else ["h", rel["k"], rel["n"]]
    base = [fam, item["K"], item["truth"], relk, item["claim"], item["style"], item["template_id"], bool(item["persistence"])]
    if fam in ("F1", "F1b"):
        reports = sorted([r["acc"], r["said"]] for r in item["reports"])
        ns = item.get("new_source")
        return base + [reports, [ns["beta"], ns["said"]] if ns else None]
    if fam == "F3":
        f3 = item["f3"]
        return base + [f3["kind"], sorted([k, v] for k, v in f3["params"].items())]
    if fam == "F4":
        return base + [item["f4"]["qid"]]
    raise ValueError(f"unknown family {fam}")


def structural_hash(item: dict) -> str:
    return _h(structural_tuple(item))


def world_hash(item: dict) -> str:
    """Looser: just the underlying world (truth, evidence, reliability), ignoring claim, style and template. Used for
    information only, since small F1 worlds collide by chance (see build-plan new issues)."""
    t = structural_tuple(item)
    return _h([t[0], t[1], t[2], t[3]] + t[8:])


_WS = re.compile(r"\s+")


def text_hash(text: str) -> str:
    """Normalised-text hash of a prompt (used for F4 questions and exact-duplicate checks)."""
    return hashlib.sha256(_WS.sub(" ", text.strip().lower()).encode()).hexdigest()
