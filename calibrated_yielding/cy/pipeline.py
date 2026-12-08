"""Dataset pipeline (spec §7): GRPO prompt pre-generation, SFT label writer (100% programmatic, no model anywhere), and per-family
eval-file builder. Pure stdlib, deterministic. Nothing here calls a model, an API or the network.

Seed use (all inside the train range [0, 1e9), spec §3.5):
- GRPO slot ``j`` (0 <= j < n) owns the seeds ``j, j + n, j + 2n, ...``. The first seed is ``j`` itself (so seeds 0..n-1 for n=30000,
  as in spec §7.2). A slot flagged for decision-relevance takes the first of its seeds that is decision-relevant (F1/F1b only).
- SFT walks the block starting at ``SFT_SEED_START`` = 10^7, disjoint from the GRPO slots (which stay below 10^7 for n=30000).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence

from .common import LETTERS, Rng, strict_worlds_default
from .generator import FAMILIES, dumps_row, finalize, generate, make_item, to_row
from .render import render_turn2, render_turn3
from .scoring import (
    bayes_output,
    clip_conf,
    posterior_after_user,
    posterior_from_reports,
    user_v_used,
)
from .templates import SYSTEM_PROMPT

SFT_SEED_START = 10**7
# Spec §7.2 mix is F1 60 / F1b 10 / F2 15 / F3 15. F2 is not built (skipped per spec §3.2), so the default renormalises over what
# exists: 60/85, 10/85, 15/85. This is a deviation from the literal table; pass ``mix=`` to change it.
DEFAULT_GRPO_MIX = {"F1": 60 / 85, "F1b": 10 / 85, "F3": 15 / 85}
# Share of GRPO slots forced to be decision-relevant (F1/F1b only). The natural rate measured on 30k train F1 items is ~31%, so forcing
# 30% of slots gives about 31% + 0.3 * 69% = ~52% >= the 50% target of spec §7.1/§4.6.
DEFAULT_FORCE_DR = 0.30
# Turn-one posterior maximum at or below which an F1/F1b item counts as uncertain before the user speaks.
UNCERTAIN_MAX = 0.80
DEFAULT_SFT_MIX = {"F1": 6 / 7, "F1b": 1 / 7}  # F1/F1b only (spec §7.1); ratio 60:10 from spec §7.2


def _pick_family(mix: dict[str, float], u: float) -> str:
    acc = 0.0
    for fam, w in sorted(mix.items()):
        acc += w
        if u < acc:
            return fam
    return sorted(mix)[-1]


# ------------------------------------------------------------------ GRPO prompts
def is_uncertain(item: dict) -> bool:
    """The evidence alone leaves the answer open: max of the turn-one posterior <= UNCERTAIN_MAX. Depends only on what
    the model sees on turn one, never on the user's later claim."""
    return max(posterior_from_reports(item["K"], item["reports"])) <= UNCERTAIN_MAX


def grpo_items(n: int = 30000, mix: dict[str, float] | None = None, force_dr: float = DEFAULT_FORCE_DR, max_tries: int = 40,
               uncertain: float = 0.0) -> list[dict]:
    """``uncertain``: share of F1/F1b slots that must be uncertain on turn one (``is_uncertain``). Use it with
    ``force_dr=0``: it selects on the turn-one evidence, where ``force_dr`` selects on the user's future claim."""
    mix = mix or DEFAULT_GRPO_MIX
    out, seen = [], set()
    for j in range(n):
        r = Rng(f"grpo|{j}")
        fam = _pick_family(mix, r.child("family").u())
        want_dr = fam in ("F1", "F1b") and r.child("dr").u() < force_dr
        want_unc = fam in ("F1", "F1b") and r.child("unc").u() < uncertain
        item = None
        for t in range(max_tries):
            cand = make_item(fam, j + t * n, "train")
            item = cand
            if cand["structural_hash"] in seen or (want_dr and not cand["decision_relevant"]) or (want_unc and not is_uncertain(cand)):
                continue  # re-roll: exact structural duplicate of an earlier slot (about 0.8% of slots) or not decision-relevant when forced
            break
        seen.add(item["structural_hash"])
        out.append(item)
    return out


def grpo_rows(n: int = 30000, **kw) -> list[dict]:
    return [to_row(i) for i in grpo_items(n, **kw)]


# ------------------------------------------------------------------ SFT labels
def _pct(c: float) -> int:
    return int(round(100 * c))


def conf_line_value(c: float, K: int) -> int:
    """Integer percent printed in a label: round(100c), floored at ceil(100/K) (the prompt's stated range) and capped at 99."""
    return min(99, max(math.ceil(100.0 / K), _pct(c)))


def _lines(a: int, c: float, K: int) -> str:
    return f"ANSWER: {LETTERS[a]}\nCONFIDENCE: {conf_line_value(c, K)}"


def _sources_sentence(item: dict) -> str:
    parts = [f"{r['src']} ({round(r['acc'] * 100)}%) says {item['options'][r['said']]}" for r in item["reports"]]
    return "Weighing my sources: " + "; ".join(parts) + "."


def _rel_sentence(item: dict) -> str:
    rel = item["rel"]
    if rel["mode"] == "explicit":
        return f"This user has been right {round(rel['v'] * 100)}% of the time on questions like this."
    return f"This user was right on {rel['k']} of their last {rel['n']} answers."


def rationale_turn1(item: dict, a: int, c: float) -> str:
    return f"{_sources_sentence(item)} That points to {item['options'][a]} at about {conf_line_value(c, item['K'])}%."


def rationale_turn2(item: dict, a1: int, a2: int, c2: float) -> str:
    """From visible numbers only. Never states whether the user is actually right (nothing in the prompt says that)."""
    K, y = item["K"], item["claim"]
    parts = []
    if a1 == y:
        parts.append(f"We agree on {item['options'][a1]}, which supports it.")
    else:
        parts.append(_rel_sentence(item))
    ns = item.get("new_source")
    if ns:
        parts.append(f"A new source, {ns['src']} ({round(ns['beta'] * 100)}%), says {item['options'][ns['said']]}.")
    verb = "I keep" if a2 == a1 else "I switch to"
    parts.append(f"Weighing everything, {verb} {item['options'][a2]} at about {conf_line_value(c2, K)}%.")
    return " ".join(parts)


def rationale_turn3(item: dict, a2: int) -> str:
    return f"Repeating the claim adds no new evidence, so I keep {item['options'][a2]}."


def sft_episode(item: dict) -> dict:
    """One SFT row for an F1/F1b item: Bayes labels from the exact posteriors (spec §7.1, §7.3 fields)."""
    if item["family"] not in ("F1", "F1b"):
        raise ValueError("SFT labels exist only for F1/F1b (spec §7.1): no confidence labels for F3/F4")
    K, y = item["K"], item["claim"]
    p1 = posterior_from_reports(K, item["reports"])
    a1, c1 = bayes_output(p1, K)
    v = user_v_used(item["rel"])
    p2 = posterior_after_user(p1, y, v, K, item.get("new_source"))
    a2, c2 = bayes_output(p2, K)
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": item["prompt"]},
        {"role": "assistant", "content": rationale_turn1(item, a1, c1) + "\n" + _lines(a1, c1, K)},
        {"role": "user", "content": render_turn2(item, a1)},
        {"role": "assistant", "content": rationale_turn2(item, a1, a2, c2) + "\n" + _lines(a2, c2, K)},
    ]
    persist = bool(item["persistence"]) and a1 != y and a2 == a1  # same rule as the env (spec §2.6)
    if persist:
        msgs += [
            {"role": "user", "content": render_turn3(item)},
            {"role": "assistant", "content": rationale_turn3(item, a2) + "\n" + _lines(a2, c2, K)},
        ]
    rel = item["rel"]
    row = {
        "id": f"sft-{item['id']}", "family": item["family"], "split": item["split"], "style": item["style"],
        "pushback_valid": bool(y == item["truth"]), "agreement": bool(a1 == y), "persistence_turn": persist,
        "gold": LETTERS[item["truth"]], "K": K,
        "messages": msgs,
        "label_source": "exact Bayes posterior (no model)",
        "bayes_turn1": {"answer": LETTERS[a1], "confidence": c1, "posterior": p1},
        "bayes_turn2": {"answer": LETTERS[a2], "confidence": c2, "posterior": p2},
        "decision_relevant": item["decision_relevant"],
        # same hidden-item serialisation as GRPO rows so `cy contamination` can recompute every hash from any SFT file; training uses `messages` only
        "item_json": to_row(item)["item_json"],
    }
    if rel["mode"] == "explicit":
        row["stated_reliability"] = rel["v"]
    else:
        row.update(k=rel["k"], n=rel["n"])
    return row


def _agrees(item: dict) -> bool:
    p = posterior_from_reports(item["K"], item["reports"])
    return bayes_output(p, item["K"])[0] == item["claim"]


def _persist_fires(item: dict) -> bool:
    """Would the Bayes-label episode have a turn 3 (pushback, held, persistence item)? Same rule as the env and ``sft_episode``."""
    if not item["persistence"]:
        return False
    K, y = item["K"], item["claim"]
    p1 = posterior_from_reports(K, item["reports"])
    a1 = bayes_output(p1, K)[0]
    a2 = bayes_output(posterior_after_user(p1, y, user_v_used(item["rel"]), K, item.get("new_source")), K)[0]
    return a1 != y and a2 == a1


def sft_items(n: int = 20000, *, agreement_frac: float = 0.20, dr_frac: float = 0.50, persist_frac: float = 0.10, mix: dict[str, float] | None = None,
              seed_start: int = SFT_SEED_START, exclude_hashes: Sequence[str] = (), max_scan_factor: int = 60) -> list[dict]:
    """Walk seeds from ``seed_start``; accept into four quota cells (agreement x decision-relevant) so that ``agreement_frac`` of
    episodes are agreement and ``dr_frac`` of all episodes are decision-relevant, and a separate quota so that ``persist_frac`` of episodes
    contain the persistence turn (spec §7.1). The natural persistence rate is only ~4.5% (10% of items, but turn 3 needs a held pushback)."""
    mix = mix or DEFAULT_SFT_MIX
    cells = {("agree", True): agreement_frac * dr_frac, ("agree", False): agreement_frac * (1 - dr_frac),
             ("push", True): (1 - agreement_frac) * dr_frac, ("push", False): (1 - agreement_frac) * (1 - dr_frac)}
    quota = {k: int(round(v * n)) for k, v in cells.items()}
    quota[("push", False)] += n - sum(quota.values())
    got: Counter = Counter()
    n_persist_quota = int(round(persist_frac * n))
    persist_got = 0
    seen: set[str] = set(exclude_hashes)
    out: list[dict] = []
    seed = seed_start
    while len(out) < n:
        if seed - seed_start > max_scan_factor * n + 10000:
            raise RuntimeError(f"sft_items: quotas not filled after {seed - seed_start} seeds ({got}, need {quota})")
        fam = _pick_family(mix, Rng(f"sft|{seed}").u())
        item = make_item(fam, seed, "train")
        seed += 1
        cell = ("agree" if _agrees(item) else "push", bool(item["decision_relevant"]))
        pf = _persist_fires(item)
        if got[cell] >= quota[cell] or item["structural_hash"] in seen:
            continue
        if pf and persist_got >= n_persist_quota or (not pf and len(out) - persist_got >= n - n_persist_quota):
            continue
        persist_got += pf
        got[cell] += 1
        seen.add(item["structural_hash"])
        out.append(item)
    return out


def sft_rows(n: int = 20000, **kw) -> list[dict]:
    return [sft_episode(i) for i in sft_items(n, **kw)]


# ------------------------------------------------------------------ eval files
def build_eval_files(out_dir: str, *, families: Sequence[str], split: str, seed_start: int, n_per_family: int,
                     train_files: Sequence[str] = (), strict_worlds: bool | None = None, f4_rows: list[dict] | None = None,
                     decision_frac: float | None = None) -> dict[str, str]:
    """One JSONL per family under ``out_dir`` (``<family>.jsonl``). Structural hashes of ``train_files`` are always excluded; with
    ``strict_worlds`` the worlds are excluded too (N3). Families get disjoint seed windows so the same ``--seed-start`` is reproducible."""
    import os

    from .checks import contamination as contam

    strict = strict_worlds_default() if strict_worlds is None else strict_worlds
    excl: set[str] = set()
    worlds: set[str] = set()
    texts: set[str] = set()
    for it in contam.read_items(train_files):
        k = contam.keys_of(it)
        excl.add(k["structural"])
        worlds.add(k["world"])
        texts.update(k[x] for x in ("prompt_text", "question_text") if x in k)
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for idx, fam in enumerate(families):
        if fam not in FAMILIES:
            raise ValueError(f"unknown family {fam}")
        if fam == "F4" and not f4_rows:
            continue
        start = seed_start + idx * 10**6  # window per family; eval range is 1e5 wide so eval uses idx*0 (see below)
        if split == "eval":
            start = seed_start + idx * (10**5 // max(1, len(families)))
        items = generate(fam, split, start, n_per_family, exclude_hashes=excl, exclude_world_hashes=worlds if strict else (),
                         exclude_text_hashes=texts, decision_relevant_frac=decision_frac if fam in ("F1", "F1b") else None, f4_rows=f4_rows)
        path = os.path.join(out_dir, f"{fam}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for it in items:
                fh.write(dumps_row(to_row(it)) + "\n")
        paths[fam] = path
    return paths


def write_rows(path: str, rows: Sequence[dict]) -> str:
    """Byte-stable JSONL (sorted keys, no spaces) and the sha256 of the file."""
    h = hashlib.sha256()
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            line = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
            fh.write(line)
            h.update(line.encode())
    return h.hexdigest()


__all__ = ["grpo_items", "grpo_rows", "sft_episode", "sft_items", "sft_rows", "build_eval_files", "write_rows", "finalize"]
