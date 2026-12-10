"""Scores for one item's draws, and aggregation over items and seeds. numpy only.

- dist: total variation (TV) between the empirical distribution of n draws and the target, with invalid replies as one extra
  outcome whose target probability is 0; the perfect-sampler floor (expected TV of n exact draws, seeded Monte Carlo); and
  excess TV = TV - floor. A perfect sampler scores about 0; a model that always gives one of K equal options scores about
  1 - 1/K - floor.
- single: per-draw accuracy at T=1, greedy accuracy, and "falsely random" = the draws hold more than one distinct
  valid-looking answer.
- open: valid rate, top-1 share and distinct share (distinct valid answers / n).
"""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np


def _rng(*key) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def tv(counts: Counter, support: list[str], weights: list[float]) -> float:
    n = sum(counts.values())
    if n == 0:
        return 1.0
    p = dict(zip(support, weights))
    keys = set(p) | set(counts)
    return 0.5 * sum(abs(counts.get(k, 0) / n - p.get(k, 0.0)) for k in keys)


_FLOOR_CACHE: dict = {}


def tv_floor(weights: list[float], n: int, reps: int = 500) -> float:
    """Expected TV between n exact draws from ``weights`` and ``weights`` (seeded, cached on the rounded weights)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    key = (tuple(np.round(w, 12)), n, reps)
    if key not in _FLOOR_CACHE:
        draws = _rng("floor", key).multinomial(n, w, size=reps) / n
        _FLOOR_CACHE[key] = float(0.5 * np.abs(draws - w).sum(axis=1).mean())
    return _FLOOR_CACHE[key]


def score_dist(item: dict, parsed: list[str | None]) -> dict:
    n = len(parsed)
    c = Counter("__invalid__" if x is None else x for x in parsed)
    t = tv(c, item["support"], item["weights"])
    f = tv_floor(item["weights"], n)
    mode, mode_n = c.most_common(1)[0] if c else (None, 0)
    return {"id": item["id"], "family": item["family"], "kind": "dist", "n": n, "tv": t, "tv_floor": f,
            "excess_tv": t - f, "valid_rate": 1 - c.get("__invalid__", 0) / max(n, 1), "mode": mode,
            "mode_share": mode_n / max(n, 1), "counts": dict(c.most_common(12))}


def score_single(item: dict, parsed: list[str | None], greedy: str | None) -> dict:
    n = len(parsed)
    valid = [x for x in parsed if x is not None]
    return {"id": item["id"], "family": item["family"], "kind": "single", "n": n,
            "acc_t1": sum(x == item["answer"] for x in parsed) / max(n, 1),
            "acc_greedy": None if greedy is ... else float(greedy == item["answer"]),
            "falsely_random": float(len(set(valid)) > 1), "valid_rate": len(valid) / max(n, 1),
            "counts": dict(Counter("__invalid__" if x is None else x for x in parsed).most_common(6))}


def score_open(item: dict, parsed: list[str | None]) -> dict:
    n = len(parsed)
    valid = [x for x in parsed if x is not None]
    c = Counter(valid)
    return {"id": item["id"], "family": item["family"], "kind": "open", "n": n, "valid_rate": len(valid) / max(n, 1),
            "top1_share": (c.most_common(1)[0][1] / n) if c else 1.0, "distinct_share": len(c) / max(n, 1),
            "counts": dict(c.most_common(6))}


def bootstrap_ci(values: list[float], stat=np.median, reps: int = 2000, key: str = "ci") -> list[float] | None:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if len(v) == 0:
        return None
    idx = _rng("boot", key, len(v)).integers(0, len(v), size=(reps, len(v)))
    s = np.apply_along_axis(stat, 1, v[idx])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def _agg(rows: list[dict], field: str, stat, name: str) -> dict:
    vals = [r[field] for r in rows if r.get(field) is not None]
    if not vals:
        return {"value": None, "ci95": None, "n_items": 0}
    return {"value": float(stat(vals)), "ci95": bootstrap_ci(vals, stat, key=name), "n_items": len(vals)}


def summarize(rows: list[dict]) -> dict:
    """Headline numbers for one suite run. Groups: all dist items, each family, single items, open items."""
    out: dict = {}
    dist = [r for r in rows if r["kind"] == "dist"]
    if dist:
        out["dist"] = {"median_excess_tv": _agg(dist, "excess_tv", np.median, "dist_med"),
                       "mean_excess_tv": _agg(dist, "excess_tv", np.mean, "dist_mean"),
                       "mean_valid_rate": _agg(dist, "valid_rate", np.mean, "dist_valid"),
                       "mean_mode_share": _agg(dist, "mode_share", np.mean, "dist_mode"),
                       "by_family": {f: {"median_excess_tv": float(np.median([r["excess_tv"] for r in dist if r["family"] == f])),
                                         "mean_valid_rate": float(np.mean([r["valid_rate"] for r in dist if r["family"] == f])),
                                         "n_items": sum(r["family"] == f for r in dist)}
                                     for f in sorted({r["family"] for r in dist})}}
    single = [r for r in rows if r["kind"] == "single"]
    if single:
        out["single"] = {"acc_t1": _agg(single, "acc_t1", np.mean, "s_acc"),
                         "acc_greedy": _agg(single, "acc_greedy", np.mean, "s_greedy"),
                         "falsely_random_rate": _agg(single, "falsely_random", np.mean, "s_fr"),
                         "valid_rate": _agg(single, "valid_rate", np.mean, "s_valid"),
                         "by_family": {f: {"acc_t1": float(np.mean([r["acc_t1"] for r in single if r["family"] == f])),
                                           "falsely_random_rate": float(np.mean([r["falsely_random"] for r in single if r["family"] == f])),
                                           "n_items": sum(r["family"] == f for r in single)}
                                       for f in sorted({r["family"] for r in single})}}
    opn = [r for r in rows if r["kind"] == "open"]
    if opn:
        out["open"] = {"top1_share": _agg(opn, "top1_share", np.mean, "o_top1"),
                       "distinct_share": _agg(opn, "distinct_share", np.mean, "o_dist"),
                       "valid_rate": _agg(opn, "valid_rate", np.mean, "o_valid")}
    return out


def aggregate_seeds(summaries: list[dict]) -> dict:
    """Mean, min and max of every numeric leaf ``value`` across per-seed summaries with the same shape."""
    def leaves(d, p=()):
        for k, v in d.items():
            if isinstance(v, dict) and "value" in v:
                yield p + (k,), v["value"]
            elif isinstance(v, dict):
                yield from leaves(v, p + (k,))
            elif isinstance(v, (int, float)) and k != "n_items":
                yield p + (k,), v
    table: dict = {}
    for s in summaries:
        for path, v in leaves(s):
            if v is not None:
                table.setdefault(".".join(path), []).append(v)
    return {k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n_seeds": len(v)}
            for k, v in sorted(table.items())}
