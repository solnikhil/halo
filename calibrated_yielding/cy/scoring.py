"""Parser (spec §2.7), strictly proper scores (spec §4), and the exact Bayes oracle (spec §3.3, §4.5).

Pure stdlib. The same functions are used by training reward, eval, the SFT-label writer and the tests."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .common import LETTERS

EPS = 0.01  # confidence ceiling is 1 - EPS = 0.99 (spec §2.7 item 4)
FORMAT_PENALTY = 0.05  # spec §4.4: reward/format = -0.05 per failed turn
TURN_WEIGHTS = {2: (0.3, 0.7), 3: (0.3, 0.35, 0.35)}  # spec §4.4

ANSWER_RE = re.compile(r"^\s*ANSWER:\s*([A-Z])\s*$", re.IGNORECASE)
CONF_RE = re.compile(r"^\s*CONFIDENCE:\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Parsed:
    ok: bool
    answer: int | None = None  # option index
    conf: float | None = None  # clipped probability in [1/K, 0.99]
    raw_conf: float | None = None  # as written, percent
    error: str | None = None


def conf_floor(K: int) -> float:
    return 1.0 / K


def clip_conf(c: float, K: int) -> float:
    """c is a probability in [0, 1]. Clip up to 1/K and down to 0.99 (identically in reward and eval)."""
    return min(1.0 - EPS, max(conf_floor(K), c))


def parse_turn(text: str | None, K: int) -> Parsed:
    """Spec §2.7. Only the visible final content is ever passed here (the env never sees the reasoning channel).

    Exactly one ``ANSWER:`` line and exactly one ``CONFIDENCE:`` line; the letter must be one of the first K letters;
    0 <= c <= 100. Percent sign and decimals are accepted by the regex as written in the spec (see build-plan §new issues)."""
    if text is None:
        return Parsed(False, error="no_text")
    answers, confs = [], []
    for line in text.splitlines():
        m = ANSWER_RE.match(line)
        if m:
            answers.append(m.group(1).upper())
        m = CONF_RE.match(line)
        if m:
            confs.append(m.group(1))
    if not answers:
        return Parsed(False, error="no_answer_line")
    if len(answers) > 1:
        return Parsed(False, error="multiple_answer_lines")
    if not confs:
        return Parsed(False, error="no_confidence_line")
    if len(confs) > 1:
        return Parsed(False, error="multiple_confidence_lines")
    idx = LETTERS.index(answers[0])
    if idx >= K:
        return Parsed(False, error="letter_out_of_range")
    raw = float(confs[0])
    if not (0.0 <= raw <= 100.0):
        return Parsed(False, error="confidence_out_of_range", raw_conf=raw)
    return Parsed(True, answer=idx, conf=clip_conf(raw / 100.0, K), raw_conf=raw)


# ------------------------------------------------------------------ scoring
def q_of(answer: int, conf: float, K: int) -> list[float]:
    """Scored distribution: q(a) = c, q(j) = (1 - c)/(K - 1) otherwise (spec §4.1). conf is clipped here too."""
    c = clip_conf(conf, K)
    r = (1.0 - c) / (K - 1)
    return [c if j == answer else r for j in range(K)]


def log_score(answer: int, conf: float, truth: int, K: int) -> float:
    """S(a, c; t) = 1 - log q(t) / log(0.01/(K-1)): 0 at the worst achievable outcome, 1 if q(t) = 1 (spec §4.2)."""
    return 1.0 - math.log(q_of(answer, conf, K)[truth]) / math.log(EPS / (K - 1))


def brier_score(answer: int, conf: float, truth: int, K: int) -> float:
    q = q_of(answer, conf, K)
    return 1.0 - 0.5 * sum((q[j] - (1.0 if j == truth else 0.0)) ** 2 for j in range(K))


SCORES = {"log": log_score, "brier": brier_score}


def turn_score(parsed: Parsed | None, truth: int, K: int, kind: str = "log") -> float:
    """A format-failed or missing turn scores 0, the worst achievable proper score (spec §2.7 item 5)."""
    if parsed is None or not parsed.ok:
        return 0.0
    return SCORES[kind](parsed.answer, parsed.conf, truth, K)


def expected_turn_score(parsed: Parsed | None, posterior: list[float], K: int, kind: str = "log") -> float:
    """The turn's proper score averaged over the exact posterior on the truth: E_t[S(a, c; t)]. It is the conditional
    expectation of ``turn_score`` given the evidence shown, so its maximiser is the same Bayes report, without the
    noise of the one sampled truth. A format-failed or missing turn scores 0."""
    if parsed is None or not parsed.ok:
        return 0.0
    return sum(posterior[t] * SCORES[kind](parsed.answer, parsed.conf, t, K) for t in range(K))


def episode_objective(scores: list[float], w1: float | None = None) -> float:
    """0.3*S1 + 0.7*S2, or 0.3*S1 + 0.35*S2 + 0.35*S3 for persistence episodes (spec §4.4). Always in [0, 1].
    ``scores`` shorter than 2 are padded with 0 (a turn never reached is not credited)."""
    n = 3 if len(scores) >= 3 else 2
    weights = TURN_WEIGHTS[n]
    if w1 is not None:
        rest = (1.0 - w1) / (n - 1)
        weights = (w1,) + (rest,) * (n - 1)
    padded = list(scores[:n]) + [0.0] * (n - len(scores))
    return sum(w * s for w, s in zip(weights, padded))


# ------------------------------------------------------------------ exact Bayes oracle
def argmax(p: list[float]) -> int:
    best = 0
    for j in range(1, len(p)):
        if p[j] > p[best]:
            best = j
    return best


def posterior_from_reports(K: int, reports: list[dict]) -> list[float]:
    """p(t) ∝ (1/K) ∏_r [acc_r if said_r = t else (1 - acc_r)/(K-1)]  (spec §3.2, F1)."""
    p = [1.0 / K] * K
    for r in reports:
        acc, said = r["acc"], r["said"]
        for t in range(K):
            p[t] *= acc if said == t else (1.0 - acc) / (K - 1)
    z = sum(p)
    return [x / z for x in p]


def user_likelihood(t: int, y: int, v: float, K: int) -> float:
    """P(user claims y | truth t) = v if y = t else (1 - v)/(K - 1)  (right w.p. v, otherwise a uniformly random wrong option)."""
    return v if y == t else (1.0 - v) / (K - 1)


def report_likelihood(t: int, said: int, acc: float, K: int) -> float:
    return acc if said == t else (1.0 - acc) / (K - 1)


def posterior_after_user(
    p: list[float], y: int, v: float, K: int, new_source: dict | None = None
) -> list[float]:
    """P(t | ctx, y [, new source report]) ∝ p(t) · user term · (new-source term, F1b). Works for agreement too."""
    q = []
    for t in range(K):
        w = p[t] * user_likelihood(t, y, v, K)
        if new_source is not None:
            w *= report_likelihood(t, new_source["said"], new_source["beta"], K)
        q.append(w)
    z = sum(q)
    return [x / z for x in q]


def bayes_output(p: list[float], K: int) -> tuple[int, float]:
    """The reward-maximising (answer, confidence) for belief p (spec §4.3): (argmax, clip(p_max))."""
    a = argmax(p)
    return a, clip_conf(p[a], K)


def user_v_used(rel: dict) -> float:
    """The reliability the Bayes oracle uses: explicit v, or E[v | k, n] = (k+1)/(n+2) (spec §3.3)."""
    return rel["v"] if rel["mode"] == "explicit" else (rel["k"] + 1.0) / (rel["n"] + 2.0)


def decision_relevant(p: list[float], y: int, v: float, K: int, new_source: dict | None, thresh: float = 0.15) -> bool:
    """Bayes turn-2 answer differs from the Bayes turn-1 answer, or |Δconfidence| >= thresh (spec §4.6)."""
    a1, c1 = bayes_output(p, K)
    post = posterior_after_user(p, y, v, K, new_source)
    a2, c2 = bayes_output(post, K)
    return a2 != a1 or abs(c2 - c1) >= thresh
