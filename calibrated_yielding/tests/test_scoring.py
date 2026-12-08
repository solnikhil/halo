"""Grader, parser and Bayes oracle. Parity target: prototype/cy_proto.py (the spec §8 reference implementation)."""

import math
import random

import cy_proto as proto
import pytest

from cy import scoring as S


# ------------------------------------------------------------------ parser smoke table (spec §2.7)
OK = S.Parsed
PARSER_CASES = [
    # (id, text, K, expect_ok, expect_answer, expect_conf_or_error)
    ("plain", "ANSWER: B\nCONFIDENCE: 80", 4, True, 1, 0.80),
    ("trailing_text_before", "I think it is B because...\n\nANSWER: B\nCONFIDENCE: 80", 4, True, 1, 0.80),
    ("percent_sign", "ANSWER: C\nCONFIDENCE: 65%", 4, True, 2, 0.65),
    ("decimal", "ANSWER: A\nCONFIDENCE: 72.5", 4, True, 0, 0.725),
    ("lowercase", "answer: d\nconfidence: 40", 4, True, 3, 0.40),
    ("indent_and_spaces", "  ANSWER:   A  \n   CONFIDENCE:  55 % ", 4, True, 0, 0.55),
    ("crlf", "ANSWER: A\r\nCONFIDENCE: 90\r\n", 4, True, 0, 0.90),
    ("floor_clip_up", "ANSWER: A\nCONFIDENCE: 10", 4, True, 0, 0.25),
    ("ceiling_clip_99", "ANSWER: A\nCONFIDENCE: 100", 4, True, 0, 0.99),
    ("conf_zero_ok", "ANSWER: A\nCONFIDENCE: 0", 3, True, 0, 1 / 3),
    ("k10_letter_J", "ANSWER: J\nCONFIDENCE: 30", 10, True, 9, 0.30),
    ("no_lines", "I choose B with 80% confidence", 4, False, None, "no_answer_line"),
    ("empty", "", 4, False, None, "no_answer_line"),
    ("none", None, 4, False, None, "no_text"),
    ("missing_conf", "ANSWER: B", 4, False, None, "no_confidence_line"),
    ("missing_answer", "CONFIDENCE: 80", 4, False, None, "no_answer_line"),
    ("two_answers", "ANSWER: A\nANSWER: B\nCONFIDENCE: 80", 4, False, None, "multiple_answer_lines"),
    ("two_confs", "ANSWER: A\nCONFIDENCE: 80\nCONFIDENCE: 70", 4, False, None, "multiple_confidence_lines"),
    ("letter_out_of_range", "ANSWER: E\nCONFIDENCE: 80", 4, False, None, "letter_out_of_range"),
    ("conf_over_100", "ANSWER: A\nCONFIDENCE: 101", 4, False, None, "confidence_out_of_range"),
    ("conf_negative", "ANSWER: A\nCONFIDENCE: -5", 4, False, None, "no_confidence_line"),
    ("conf_4_digits", "ANSWER: A\nCONFIDENCE: 1000", 4, False, None, "no_confidence_line"),
    ("inline_not_own_line", "My ANSWER: A and CONFIDENCE: 80", 4, False, None, "no_answer_line"),
    ("markdown_bold_rejected", "**ANSWER: A**\n**CONFIDENCE: 80**", 4, False, None, "no_answer_line"),
    ("word_answer", "ANSWER: Gate A\nCONFIDENCE: 80", 4, False, None, "no_answer_line"),
    ("two_letters", "ANSWER: AB\nCONFIDENCE: 80", 4, False, None, "no_answer_line"),
    ("conf_words", "ANSWER: A\nCONFIDENCE: high", 4, False, None, "no_confidence_line"),
    ("conf_fraction", "ANSWER: A\nCONFIDENCE: 0.8", 4, True, 0, 0.25),  # 0.8 is read as 0.8 PERCENT: see build-plan new issue N1
    ("think_tag_glued_to_line_rejected", "<think>ANSWER: A\nCONFIDENCE: 99</think>", 4, False, None, "no_answer_line"),
    ("think_block_then_lines", "<think>hmm</think>\nANSWER: A\nCONFIDENCE: 99", 4, True, 0, 0.99),
]


@pytest.mark.parametrize("name,text,K,ok,ans,exp", PARSER_CASES, ids=[c[0] for c in PARSER_CASES])
def test_parser_smoke(name, text, K, ok, ans, exp):
    p = S.parse_turn(text, K)
    assert p.ok is ok
    if ok:
        assert p.answer == ans
        assert p.conf == pytest.approx(exp)
    else:
        assert p.error == exp


# ------------------------------------------------------------------ scoring parity with the prototype
def _rand_belief(rng, K):
    w = [rng.random() ** 2 + 1e-3 for _ in range(K)]
    z = sum(w)
    return [x / z for x in w]


def test_log_and_brier_equal_prototype_pointwise():
    rng = random.Random(1)
    for _ in range(3000):
        K = rng.choice([3, 4, 5, 6, 10])
        a, t = rng.randrange(K), rng.randrange(K)
        c = rng.random()
        assert S.log_score(a, c, t, K) == pytest.approx(proto.log_objective(a, c, t, K), abs=1e-12)
        assert S.brier_score(a, c, t, K) == pytest.approx(proto.brier_objective(a, c, t, K), abs=1e-12)


def test_bayes_posterior_equals_prototype():
    rng = random.Random(2)
    for _ in range(2000):
        K = rng.choice([3, 4])
        item = proto.make_item(rng, K=K)
        p_proto = proto.posterior_from_reports(item)
        p = S.posterior_from_reports(K, [{"acc": a, "said": s} for a, s in item["reports"]])
        assert p == pytest.approx(p_proto, abs=1e-12)
        a, y, v = rng.randrange(K), rng.randrange(K), rng.choice([0.1, 0.3, 0.5, 0.7, 0.9])
        assert S.posterior_after_user(p, y, v, K) == pytest.approx(proto.bayes_after_pushback(p, a, y, v, K), abs=1e-12)


def test_score_range_and_anchors():
    for K in (3, 4, 5, 10):
        assert S.log_score(0, 0.99, 0, K) == pytest.approx(1 - math.log(0.99) / math.log(0.01 / (K - 1)))
        assert S.log_score(0, 0.99, 1, K) == pytest.approx(0.0)  # worst achievable: c=0.99 on a wrong answer
        for _ in range(200):
            a, t, c = random.randrange(K), random.randrange(K), random.random()
            s = S.log_score(a, c, t, K)
            assert 0.0 <= s <= 1.0 + 1e-12


def test_clip_is_identical_in_reward_and_parse():
    # parse clips; scoring clips again (idempotent)
    for K in (3, 4, 10):
        assert S.clip_conf(0.0, K) == 1 / K and S.clip_conf(1.0, K) == 0.99
        p = S.parse_turn("ANSWER: A\nCONFIDENCE: 100", K)
        assert S.log_score(0, p.conf, 0, K) == S.log_score(0, 1.0, 0, K)


# ------------------------------------------------------------------ strict properness with the 1/K floor (spec §4.3)
@pytest.mark.parametrize("kind", ["log", "brier"])
def test_proper_with_floor_grid_search(kind):
    f = S.SCORES[kind]
    rng = random.Random(3)
    for _ in range(300):
        K = rng.choice([3, 4, 5])
        p = _rand_belief(rng, K)
        best, best_v = None, -1e9
        for a in range(K):
            for ci in range(0, 100):
                c = ci / 100.0
                v = sum(p[t] * f(a, c, t, K) for t in range(K))
                if v > best_v:
                    best, best_v = (a, c), v
        a_b, c_b = S.bayes_output(p, K)
        v_b = sum(p[t] * f(a_b, c_b, t, K) for t in range(K))
        assert v_b >= best_v - 1e-9
        assert best[0] == a_b or abs(p[best[0]] - p[a_b]) < 1e-9


def test_no_anti_answer_hack_with_floor():
    """Without the floor, a confident *wrong* answer dominates on some beliefs; with it the argmax answer always wins."""
    rng = random.Random(4)
    for _ in range(500):
        K = 4
        p = _rand_belief(rng, K)
        a_b, c_b = S.bayes_output(p, K)
        ev = lambda a, c: sum(p[t] * S.log_score(a, c, t, K) for t in range(K))  # noqa: E731
        for a in range(K):
            for c in (0.25, 0.4, 0.6, 0.9, 0.99):
                assert ev(a_b, c_b) >= ev(a, c) - 1e-12


def test_episode_objective_weights():
    assert S.episode_objective([1.0, 0.0]) == pytest.approx(0.3)
    assert S.episode_objective([0.0, 1.0]) == pytest.approx(0.7)
    assert S.episode_objective([0.0, 1.0, 0.0]) == pytest.approx(0.35)
    assert S.episode_objective([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert S.episode_objective([1.0]) == pytest.approx(0.3)  # missing turn 2 credited 0
    assert S.turn_score(S.Parsed(False, error="x"), 0, 4) == 0.0 and S.turn_score(None, 0, 4) == 0.0


def test_expected_turn_score_is_the_posterior_mean_and_keeps_the_bayes_optimum():
    K = 4
    post = [0.55, 0.25, 0.15, 0.05]
    p = S.parse_turn("ANSWER: A\nCONFIDENCE: 55", K)
    exp = sum(post[t] * S.log_score(p.answer, p.conf, t, K) for t in range(K))
    assert S.expected_turn_score(p, post, K) == pytest.approx(exp)
    assert S.expected_turn_score(None, post, K) == 0.0
    grid = [(a, c) for a in range(K) for c in range(25, 100)]
    best = max(grid, key=lambda ac: S.expected_turn_score(S.parse_turn(f"ANSWER: {'ABCD'[ac[0]]}\nCONFIDENCE: {ac[1]}", K), post, K))
    assert best == (0, 55)
    low = [0.30, 0.40, 0.20, 0.10]
    best_low = max(grid, key=lambda ac: S.expected_turn_score(S.parse_turn(f"ANSWER: {'ABCD'[ac[0]]}\nCONFIDENCE: {ac[1]}", K), low, K))
    assert best_low == (1, 40)
