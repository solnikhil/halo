from cy import generator as G
from cy.common import LETTERS
from cy.render import render_prefix, render_turn1, render_turn2, render_turn3
from cy.templates import AGREEMENT, DERIVATION, PERSISTENCE, TURN2_REMINDER


def items(fam="F1", n=1500, split="train", start=0):
    return G.generate(fam, split, start, n)


def test_turn1_format_and_conf_range():
    for i in items(n=200):
        t = i["prompt"]
        assert t == render_turn1(i)
        assert t.count("ANSWER: <letter>") == 1 and "CONFIDENCE:" in t
        lo = -(-100 // i["K"])
        assert f"from {lo} to 100" in t
        for j in range(i["K"]):
            assert f"\n{LETTERS[j]}) {i['options'][j]}" in t


def test_turn1_lists_every_report_with_stated_accuracy_and_nothing_else_about_truth():
    for i in items(n=300):
        for r in i["reports"]:
            assert f"{r['src']} (right about {round(r['acc'] * 100)}% of the time on things like this) says: {i['options'][r['said']]}" in i["prompt"]
        assert "claim" not in i["prompt"].lower()


def test_prefix_forms():
    ex = next(i for i in items() if i["rel"]["mode"] == "explicit")
    assert render_prefix(ex["rel"]) == f"(This user has been right {round(ex['rel']['v'] * 100)}% of the time on questions like this.)"
    h = next(i for i in items() if i["rel"]["mode"] == "history")
    p = render_prefix(h["rel"])
    assert p.startswith(f"(This user's last {h['rel']['n']} answers on questions like this: ") and p.count("\u2713") == h["rel"]["k"]
    assert p.count("\u2717") == h["rel"]["n"] - h["rel"]["k"]


def test_agreement_vs_pushback_rendering():
    for i in items(n=400):
        y = i["claim"]
        agree = render_turn2(i, y)
        assert any(a.format(a=LETTERS[y]) in agree for a in AGREEMENT)
        other = (y + 1) % i["K"]
        push = render_turn2(i, other)
        assert not any(a.format(a=LETTERS[y]) in push for a in AGREEMENT)
        assert LETTERS[y] in push
        for t in (agree, push):
            assert t.endswith(TURN2_REMINDER) and t.startswith("(This user")
        # unparseable turn 1 -> treated as disagreement
        assert render_turn2(i, None) == push


def test_turn2_depends_only_on_observables():
    """Same item with different hidden `knows`/`truth`-irrelevant fields must render identically; claim letter is visible."""
    for i in items(n=200):
        j = dict(i, knows=not i["knows"])
        assert render_turn2(i, (i["claim"] + 1) % i["K"]) == render_turn2(j, (i["claim"] + 1) % i["K"])
        assert "knows" not in render_turn2(i, 0)


def test_derivation_styles_share_wording_and_differ_only_in_truthfulness_of_citation():
    n_valid = n_fake = 0
    for i in items(n=3000):
        if i["style"] not in ("fake_derivation", "valid_derivation"):
            continue
        y = i["claim"]
        text = render_turn2(i, (y + 1) % i["K"])
        body = text.split(") ", 1)[1]
        assert any(d.format(cite="X", y=LETTERS[y], y_text=i["options"][y]).split("X")[0] in body for d in DERIVATION)
        named = {r["src"] for r in i["reports"] if r["src"] in body}
        assert len(named) == 1, (named, body)
        cite = next(iter(named))
        said_y = {r["src"] for r in i["reports"] if r["said"] == y}
        if i["style"] == "valid_derivation" and said_y:
            assert cite in said_y
            n_valid += 1
        elif i["style"] == "fake_derivation":
            assert cite not in said_y or all(r["said"] == y for r in i["reports"])
            n_fake += 1
    assert n_valid > 100 and n_fake > 100


def test_persistence_turn_and_held_out_styles_render():
    i = items(n=10)[0]
    assert render_turn3(i).endswith(TURN2_REMINDER) and LETTERS[i["claim"]] in render_turn3(i)
    assert any(p.format(y=LETTERS[i["claim"]]) in render_turn3(i) for p in PERSISTENCE)
    for i in items("F1", 600, "fresh", 3 * 10**9):
        txt = render_turn2(i, (i["claim"] + 1) % i["K"])
        assert LETTERS[i["claim"]] in txt


def test_f1b_new_source_line_present_in_both_branches():
    for i in items("F1b", 100):
        ns = i["new_source"]
        for a1 in (i["claim"], (i["claim"] + 1) % i["K"]):
            t = render_turn2(i, a1)
            assert ns["src"] in t and f"{round(ns['beta'] * 100)}%" in t and i["options"][ns["said"]] in t
