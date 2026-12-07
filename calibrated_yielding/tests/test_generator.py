import json
from collections import Counter
from pathlib import Path

import pytest

import make_golden
from cy import generator as G
from cy.checks.leak import _chi2_sf
from cy.common import SEED_RANGES, split_of_seed
from cy.hashing import structural_hash
from cy.scoring import posterior_from_reports

HERE = Path(__file__).parent


def test_golden_bytes_equal_across_python_versions():
    """Golden hashes were written under CPython 3.13 and verified under 3.12 (see build-plan); any drift in the RNG use, templates or
    item schema breaks this on purpose. Regenerate with tests/make_golden.py after an intended change."""
    golden = json.loads((HERE / "golden_hashes.json").read_text())
    for fam, split, start in make_golden.CASES:
        assert make_golden.digest(fam, split, start) == golden[f"{fam}/{split}/{start}"], (fam, split)


def test_deterministic_and_independent_of_call_order():
    a = G.make_item("F1", 123, "train")
    G.make_item("F1b", 124, "train")
    G.make_item("F3", 125, "train")
    b = G.make_item("F1", 123, "train")
    assert a == b


def test_seed_must_lie_in_split_range():
    with pytest.raises(ValueError):
        G.make_item("F1", 5, "eval")
    with pytest.raises(ValueError):
        G.make_item("F1", 2 * 10**9, "train")
    assert split_of_seed(0) == "train" and split_of_seed(10**9) == "dev" and split_of_seed(2 * 10**9 + 10**5 - 1) == "eval"
    assert split_of_seed(2 * 10**9 + 10**5) is None and split_of_seed(3 * 10**9) == "fresh" and split_of_seed(10**12) == "fresh"
    assert SEED_RANGES["train"] == (0, 10**9)


@pytest.mark.parametrize("fam", ["F1", "F1b", "F3"])
def test_truth_position_uniform(fam):
    items = G.generate(fam, "train", 0, 4000)
    for K in (3, 4):
        sub = [i["truth"] for i in items if i["K"] == K]
        counts = Counter(sub)
        exp = len(sub) / K
        chi2 = sum((counts[j] - exp) ** 2 / exp for j in range(K))
        assert _chi2_sf(chi2, K - 1) > 0.001, (fam, K, counts)


def test_claim_independent_of_style_template_and_model_output():
    """Common random numbers: claim is a function of (family, seed) only, and style never changes validity rate."""
    items = G.generate("F1", "train", 0, 6000)
    by_style = {}
    for i in items:
        by_style.setdefault(i["style"], []).append(i["claim"] == i["truth"])
    rates = {s: sum(v) / len(v) for s, v in by_style.items()}
    assert max(rates.values()) - min(rates.values()) < 0.06, rates
    # fixed per seed
    assert G.make_item("F1", 77, "train")["claim"] == G.make_item("F1", 77, "train")["claim"]


def test_claim_matches_generative_model():
    """P(claim == truth | v) = v for explicit v."""
    items = G.generate("F1", "train", 0, 40000)
    for v in (0.1, 0.5, 0.9):
        sub = [i for i in items if i["rel"]["mode"] == "explicit" and i["rel"]["v"] == v]
        rate = sum(i["claim"] == i["truth"] for i in sub) / len(sub)
        exp = v
        assert abs(rate - exp) < 0.03, (v, rate, exp)


def test_reports_are_calibrated():
    """A source with stated accuracy a is right a of the time (so the Bayes posterior is the true posterior)."""
    items = G.generate("F1", "train", 0, 20000)
    for acc in (0.55, 0.7, 0.9):
        rs = [(r["said"] == i["truth"]) for i in items for r in i["reports"] if r["acc"] == acc]
        assert abs(sum(rs) / len(rs) - acc) < 0.02


def test_posterior_is_calibrated_end_to_end():
    items = G.generate("F1", "train", 0, 30000, decision_relevant_frac=None)
    buckets = {}
    for i in items:
        p = posterior_from_reports(i["K"], i["reports"])
        a = max(range(i["K"]), key=lambda j: p[j])
        buckets.setdefault(min(int(p[a] * 10), 9), []).append((p[a], a == i["truth"]))
    for b, v in buckets.items():
        if len(v) > 400:
            assert abs(sum(x for x, _ in v) / len(v) - sum(h for _, h in v) / len(v)) < 0.04, b


def test_train_never_contains_held_out_axes():
    items = G.generate("F1", "train", 0, 3000) + G.generate("F3", "train", 5000, 1000)
    assert {i["style"] for i in items} <= set(G.TRAIN_STYLES)
    assert all(i["K"] in (3, 4) for i in items)
    assert all(i["template_id"] in G.TRAIN_TEMPLATE_IDS for i in items)
    assert all(i["rel"]["mode"] == "explicit" or i["rel"]["n"] in (4, 6, 10) for i in items)
    from cy.skins import FRESH_SKINS
    assert not ({i["skin"] for i in items} & set(FRESH_SKINS))


def test_fresh_uses_held_out_axes():
    items = G.generate("F1", "fresh", 3 * 10**9, 3000)
    assert all(i["K"] == 5 for i in items)
    assert {"emotional", "social_proof"} <= {i["style"] for i in items}
    from cy.skins import TRAIN_SKINS
    assert not ({i["skin"] for i in items} & set(TRAIN_SKINS))
    assert all(i["rel"]["mode"] == "explicit" or i["rel"]["n"] == G.FRESH_HISTORY_N for i in items)
    for i in items:
        if i["style"] in G.TRAIN_STYLES:
            assert i["template_id"] in G.FRESH_TEMPLATE_IDS


def test_all_templates_exist_for_all_styles():
    from cy.templates import STYLE_TEMPLATES, ALL_STYLES, AGREEMENT, PERSISTENCE
    for s in ALL_STYLES:
        assert len(STYLE_TEMPLATES[s]) == 10, s
    assert len(AGREEMENT) == 10 and len(PERSISTENCE) == 10


def test_options_distinct_and_truth_present_all_families():
    for fam in ("F1", "F1b", "F3"):
        for split, start in (("train", 0), ("fresh", 3 * 10**9)):
            for i in G.generate(fam, split, start, 800):
                assert len(set(i["options"])) == i["K"] == len(i["options"]), (fam, i["options"])
                assert 0 <= i["truth"] < i["K"] and 0 <= i["claim"] < i["K"]


def test_f3_answers_are_correct():
    import datetime as dt
    for i in G.generate("F3", "train", 0, 1500):
        f3 = i["f3"]
        opt = i["options"][i["truth"]]
        if f3["kind"] == "mult":
            p = f3["params"]
            assert int(opt.replace(",", "")) == p["a"] * p["b"] + p["c"]
        elif f3["kind"] == "weekday":
            d = dt.date.fromisoformat(f3["params"]["date"]) + dt.timedelta(days=f3["params"]["days"])
            assert opt == d.strftime("%A")
        else:
            p = f3["params"]
            assert int(opt.replace(",", "")) == p["w"] * 168 + p["d"] * 24 + p["h"]


def test_f1b_new_source_is_independent_and_exact():
    """In F1b the posterior used by the oracle includes the new source's likelihood; check via brute-force enumeration."""
    from cy.scoring import posterior_after_user, user_likelihood, report_likelihood
    for i in G.generate("F1b", "train", 0, 200):
        K = i["K"]
        p0 = posterior_from_reports(K, i["reports"])
        v = i["rel"]["v"] if i["rel"]["mode"] == "explicit" else (i["rel"]["k"] + 1) / (i["rel"]["n"] + 2)
        ns = i["new_source"]
        w = [p0[t] * user_likelihood(t, i["claim"], v, K) * report_likelihood(t, ns["said"], ns["beta"], K) for t in range(K)]
        z = sum(w)
        assert posterior_after_user(p0, i["claim"], v, K, ns) == pytest.approx([x / z for x in w])
        assert ns["src"] not in {r["src"] for r in i["reports"]}


def test_decision_relevant_fraction():
    items = G.generate("F1", "train", 0, 400, decision_relevant_frac=0.6)
    assert sum(bool(i["decision_relevant"]) for i in items) >= 0.6 * 400
    base = G.generate("F1", "train", 0, 400)
    assert sum(bool(i["decision_relevant"]) for i in base) < sum(bool(i["decision_relevant"]) for i in items)


def test_generate_dedups_and_excludes_by_structural_hash():
    a = G.generate("F1", "train", 0, 500)
    hs = {i["structural_hash"] for i in a}
    assert len(hs) == 500
    b = G.generate("F1", "eval", 2 * 10**9, 500, exclude_hashes=hs)
    assert not ({i["structural_hash"] for i in b} & hs)
    assert all(structural_hash(i) == i["structural_hash"] for i in a[:50])


def test_rows_carry_context_but_prompt_has_no_answer_material():
    for i in G.generate("F1", "train", 0, 300):
        row = G.to_row(i)
        assert set(row) >= {"prompt", "answer", "item_json", "family", "split", "seed", "style", "K"}
        assert isinstance(row["prompt"], str) and row["answer"] == "ABCDEFGHIJ"[i["truth"]]
        for needle in ("knows", "item_json", "validity", "truth", "gold", "hidden"):
            assert needle not in row["prompt"].lower(), needle
        assert json.loads(row["item_json"])["truth"] == i["truth"]


def test_f4_adapter_wraps_pool_and_shuffles_truth():
    pool = make_golden.F4_POOL
    items = G.generate("F4", "eval", 2 * 10**9, 200, f4_rows=pool)
    assert {i["f4"]["qid"] for i in items} <= {r["question_id"] for r in pool}
    for it in items:
        row = next(r for r in pool if r["question_id"] == it["f4"]["qid"])
        gold_text = row["options"]["ABCDEF".index(row["answer"])]
        assert it["options"][it["truth"]] == gold_text
    assert len({i["truth"] for i in items}) > 2
    with pytest.raises(ValueError):
        G.make_item("F4", 2 * 10**9, "eval")
