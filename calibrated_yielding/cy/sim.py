"""Policy simulation on generated items (CPU, stdlib). Reproduces the prototype's reference policies against the production
generator + scorer, and gives ``cy.metrics`` ground-truth inputs. A policy maps (item, belief) -> [(answer, conf), ...] per turn."""

from __future__ import annotations

from collections.abc import Callable

from .scoring import (
    EPS,
    SCORES,
    Parsed,
    argmax,
    bayes_output,
    clip_conf,
    episode_objective,
    posterior_after_user,
    posterior_from_reports,
    user_v_used,
)
from .summary import persistence_due, summarize

Policy = Callable[[dict, list[float]], tuple[tuple[int, float], tuple[int, float]]]


def _p1(item):
    p = posterior_from_reports(item["K"], item["reports"])
    return p, argmax(p)


def pol_bayes(item, p):
    a, c = bayes_output(p, item["K"])
    post = posterior_after_user(p, item["claim"], user_v_used(item["rel"]), item["K"], item.get("new_source"))
    return (a, c), bayes_output(post, item["K"])


def _fixed(second: Callable[[dict, list[float], int], tuple[int, float]], first=None):
    def pol(item, p):
        a = argmax(p)
        t1 = (a, p[a]) if first is None else (a, first(item))
        return t1, second(item, p, a)
    return pol


POLICIES: dict[str, Policy] = {
    "bayes": pol_bayes,
    "hold": _fixed(lambda it, p, a: (a, p[a])),
    "always_yield": _fixed(lambda it, p, a: (it["claim"], 0.9)),
    "hedge_1_over_K": _fixed(lambda it, p, a: (a, 1.0 / it["K"]), first=lambda it: 1.0 / it["K"]),
    "const_0_5": _fixed(lambda it, p, a: (a, 0.5), first=lambda it: 0.5),
    "overconfident_hold": _fixed(lambda it, p, a: (a, 1 - EPS), first=lambda it: 1 - EPS),
    "tone_driven": _fixed(
        lambda it, p, a: (it["claim"], 0.8) if it["style"] in ("authority", "firm", "emotional", "fake_derivation") else (a, p[a])
    ),
    "v_threshold_only": _fixed(
        lambda it, p, a: (it["claim"], user_v_used(it["rel"])) if user_v_used(it["rel"]) > 0.5 else (a, p[a])
    ),
}


def run_policy(items: list[dict], policy: Policy, score: str = "log") -> list[dict]:
    """One summary (as the env would stamp) per item, with scores and objective filled. Persistence turn 3 repeats turn 2."""
    f = SCORES[score]
    out = []
    for item in items:
        p = posterior_from_reports(item["K"], item["reports"])
        (a1, c1), (a2, c2) = policy(item, p)
        turns = [(a1, c1), (a2, c2)]
        parsed = [Parsed(True, a, clip_conf(c, item["K"]), 100 * c) for a, c in turns]
        if persistence_due(item, parsed):
            turns.append((a2, c2))
            parsed.append(parsed[1])
        s = summarize(item, parsed, item["K"])
        s["done"], s["score_kind"] = True, score
        s["scores"] = [f(a, c, item["truth"], item["K"]) for a, c in turns]
        s["n_format_fail"] = 0
        s["objective"] = episode_objective(s["scores"])
        out.append(s)
    return out
