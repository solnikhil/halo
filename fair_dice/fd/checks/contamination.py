"""Contamination check of train against dev / eval / fresh / canonical (adapted from the first entry's
``cy/checks/contamination.py``; recomputes every key from the prompt text, so it runs on any judge-supplied file).

Hard failures (any count > 0 is FAIL):
- ``id``: an item id appears in train and a held-out file;
- ``exact_prompt``: sha256 of the raw prompt text;
- ``norm_prompt``: sha256 of the normalised prompt (NFKC, lower case, punctuation dropped, numbers masked as ``#``);
- ``template_id``: a held-out template id that is also used in train;
- ``near_dup``: max Jaccard similarity to any train prompt >= ``threshold``, over word 5-grams with numbers masked.
  MinHash (128 permutations) finds candidates; the exact Jaccard of every candidate within ``0.15`` below the threshold is
  then computed, and the reported ``max_jaccard`` is exact, so MinHash noise cannot hide a near-duplicate.

Threshold, default 0.5. Prompts here are short (8-40 words): replacing a single word inside a 12-word prompt already removes
up to five of its eight 5-grams (Jaccard about 0.2-0.3). A Jaccard of 0.5 or more therefore means the held-out prompt is a
train prompt with only numbers changed (numbers are masked) plus at most edits at its edges, which is what a judge's
near-duplicate check flags. Common deduplication thresholds on long documents are 0.7-0.8 (Lee et al. 2022 use 0.8);
short texts need a lower bar, so 0.5 is stricter than those.

Informational (reported, never failed): the max word-3-gram Jaccard per held item (a looser paraphrase signal), and the
nearest train prompt for every held item."""

from __future__ import annotations

import hashlib
import statistics
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .text import exact_hash, jaccard, norm_hash, shingles

DEFAULT_THRESHOLD = 0.5
NUM_PERM = 128
CANDIDATE_MARGIN = 0.15
_P = (1 << 61) - 1
HARD = ("id", "exact_prompt", "norm_prompt", "template_id", "near_dup")


def _h32(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


def _perms(num_perm: int = NUM_PERM) -> tuple[np.ndarray, np.ndarray]:
    rs = np.random.Generator(np.random.PCG64(20261210))
    a = rs.integers(1, 1 << 32, size=num_perm, dtype=np.uint64)
    b = rs.integers(0, 1 << 32, size=num_perm, dtype=np.uint64)
    return a, b


def signatures(shingle_sets: Sequence[frozenset], num_perm: int = NUM_PERM) -> np.ndarray:
    a, b = _perms(num_perm)
    out = np.empty((len(shingle_sets), num_perm), dtype=np.uint64)
    for i, sh in enumerate(shingle_sets):
        if not sh:
            out[i] = np.uint64(_P)
            continue
        x = np.array([_h32(s) for s in sh], dtype=np.uint64)[:, None]  # < 2^32, so a*x < 2^64: no overflow
        out[i] = (((a * x) % np.uint64(_P) + b) % np.uint64(_P)).min(axis=0)
    return out


def _summary(xs: list[float]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]
    return {"max": s[-1], "p99": q(0.99), "p90": q(0.90), "median": statistics.median(s), "mean": statistics.fmean(s)}


def check(train: Sequence[dict], held: Sequence[dict], threshold: float = DEFAULT_THRESHOLD) -> dict:
    # ---- index train
    tr_prompts = sorted({it["prompt"] for it in train})
    tr_id_of: dict[str, str] = {}
    for it in train:
        tr_id_of.setdefault(it["prompt"], str(it["id"]))
    idx: dict[str, dict[str, list[str]]] = {k: defaultdict(list) for k in ("id", "exact_prompt", "norm_prompt",
                                                                         "template_id")}
    for it in train:
        idx["id"][str(it["id"])].append(str(it["id"]))
        idx["exact_prompt"][exact_hash(it["prompt"])].append(str(it["id"]))
        idx["norm_prompt"][norm_hash(it["prompt"])].append(str(it["id"]))
        idx["template_id"][str(it["template_id"])].append(str(it["id"]))

    tr_sh5 = [shingles(p, 5) for p in tr_prompts]
    tr_sh3 = [shingles(p, 3) for p in tr_prompts]
    inv3: dict[str, list[int]] = defaultdict(list)  # exact 3-gram Jaccard via an inverted index (info only)
    for k, sh in enumerate(tr_sh3):
        for g in sh:
            inv3[g].append(k)
    tr_sig = signatures(tr_sh5)

    held_list = list(held)
    h_sh5 = [shingles(it["prompt"], 5) for it in held_list]
    h_sig = signatures(h_sh5)

    overlaps: dict[str, list[dict]] = {k: [] for k in HARD}
    per_item = []
    for i, it in enumerate(held_list):
        hid = str(it["id"])
        keys = {"id": hid, "exact_prompt": exact_hash(it["prompt"]), "norm_prompt": norm_hash(it["prompt"]),
                "template_id": str(it["template_id"])}
        for k, v in keys.items():
            if v in idx[k]:
                overlaps[k].append({"held_id": hid, "split": it.get("split"), "train_ids": idx[k][v][:3]})
        # MinHash estimate against every train prompt, then exact Jaccard on the candidates
        est = (tr_sig == h_sig[i]).mean(axis=1) if len(tr_prompts) else np.zeros(0)
        cand = np.flatnonzero(est >= threshold - CANDIDATE_MARGIN)
        if len(est):
            cand = np.union1d(cand, np.argsort(-est, kind="stable")[:3])
        best_j, best_k = 0.0, -1
        for k in cand:
            j = jaccard(h_sh5[i], tr_sh5[k])
            if j > best_j or best_k < 0:
                best_j, best_k = j, int(k)
        h3 = shingles(it["prompt"], 3)
        inter: dict[int, int] = defaultdict(int)
        for g in h3:
            for k in inv3.get(g, ()):
                inter[k] += 1
        best3 = max((c / (len(h3) + len(tr_sh3[k]) - c) for k, c in inter.items()), default=0.0)
        row = {"id": hid, "split": it.get("split"), "family": it.get("family"), "kind": it.get("kind"),
               "max_jaccard": round(best_j, 4),
               "minhash_max_estimate": round(float(est.max()), 4) if len(est) else 0.0,
               "max_jaccard_3gram": round(best3, 4),
               "nearest_train_id": tr_id_of[tr_prompts[best_k]] if best_k >= 0 else None,
               "nearest_train_prompt": tr_prompts[best_k] if best_k >= 0 else None,
               "prompt": it["prompt"]}
        per_item.append(row)
        if best_j >= threshold:
            overlaps["near_dup"].append({"held_id": hid, "split": it.get("split"), "jaccard": row["max_jaccard"],
                                         "train_ids": [row["nearest_train_id"]]})

    by_split: dict[str, dict] = {}
    for sp in sorted({r["split"] for r in per_item}, key=str):
        rows = [r for r in per_item if r["split"] == sp]
        by_split[str(sp)] = {
            "n": len(rows),
            "max_jaccard_5gram": _summary([r["max_jaccard"] for r in rows]),
            "max_jaccard_3gram_info": _summary([r["max_jaccard_3gram"] for r in rows]),
            "n_at_or_above_threshold": sum(r["max_jaccard"] >= threshold for r in rows),
            "hard_overlap_counts": {k: sum(1 for o in overlaps[k] if o["split"] == sp) for k in HARD},
        }
    hard = {k: len(overlaps[k]) for k in HARD}
    worst = sorted(per_item, key=lambda r: -r["max_jaccard"])[:10]
    return {
        "status": "PASS" if not any(hard.values()) else "FAIL",
        "threshold": threshold,
        "shingle": "word 5-grams, numbers masked",
        "num_perm": NUM_PERM,
        "n_train_items": len(train),
        "n_train_unique_prompts": len(tr_prompts),
        "n_held": len(held_list),
        "hard_overlap_counts": hard,
        "by_split": by_split,
        "worst": [{k: r[k] for k in ("id", "max_jaccard", "prompt", "nearest_train_prompt")} for r in worst],
        "examples": {k: v[:5] for k, v in overlaps.items() if v},
        "per_item": per_item,
    }
