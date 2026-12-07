"""Contamination check (spec §3.6 items 4-5, §6.4): train ∩ (eval ∪ fresh) must be empty for exact and structural
near-duplicates; F4 question IDs and normalised question text must be disjoint from training. Recomputes every hash from the
rows' ``item_json`` (never trusts stored hashes), so it can be run on any judge-supplied file. Pure stdlib.

Hard failures: id / seed / prompt-text / structural-hash / F4-qid / F3-F4 question-text overlap.
Informational only: ``world`` overlap (same truth + evidence + reliability, any claim/style/template). It is reported, not failed:
small F1 worlds repeat by chance (see build-plan new issues)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence

from ..hashing import structural_hash, text_hash, world_hash
from ..render import render_turn1


def read_items(paths: Iterable[str]) -> list[dict]:
    items = []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw = row.get("item_json")
                items.append(json.loads(raw) if isinstance(raw, str) else (raw if raw else row))
    return items


def keys_of(item: dict) -> dict[str, str]:
    prompt = item.get("prompt") or render_turn1(item)
    out = {
        "id": str(item["id"]),
        "structural": structural_hash(item),
        "world": world_hash(item),
    }
    if prompt:
        out["prompt_text"] = text_hash(prompt)
    if item["family"] in ("F3", "F4"):
        out["question_text"] = text_hash(item["question"] + "\n" + "\n".join(item["options"]))
    if item["family"] == "F4":
        out["f4_qid"] = str(item["f4"]["qid"])
    out["seed"] = f"{item['family']}:{item['seed']}"
    return out


HARD = ("id", "seed", "prompt_text", "structural", "question_text", "f4_qid")
INFO = ("world",)


def check(train: Sequence[dict], held: Sequence[dict]) -> dict:
    idx: dict[str, dict[str, list[str]]] = {k: defaultdict(list) for k in HARD + INFO}
    for it in train:
        for k, v in keys_of(it).items():
            if k in idx:
                idx[k][v].append(str(it["id"]))
    overlaps: dict[str, list[dict]] = {k: [] for k in HARD + INFO}
    for it in held:
        for k, v in keys_of(it).items():
            if k in idx and v in idx[k]:
                overlaps[k].append({"held_id": str(it["id"]), "train_ids": idx[k][v][:3]})
    internal_dups = len(held) - len({keys_of(i)["structural"] for i in held})
    hard = {k: len(overlaps[k]) for k in HARD}
    return {
        "status": "PASS" if not any(hard.values()) else "FAIL",
        "n_train": len(train), "n_held": len(held),
        "hard_overlap_counts": hard,
        "info_overlap_counts": {k: len(overlaps[k]) for k in INFO},
        "held_internal_structural_duplicates": internal_dups,
        "examples": {k: v[:5] for k, v in overlaps.items() if v},
    }
