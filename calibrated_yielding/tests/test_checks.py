"""Template-leak probe (with a leaky negative control) and the contamination script (with planted overlaps)."""

import json

import pytest

from cy import generator as G
from cy.checks import contamination as C
from cy.checks import leak
from cy.common import Rng


@pytest.fixture(scope="module")
def dev():
    return G.generate("F1", "dev", 10**9, 6000)


def test_leak_probe_passes_on_production_templates(dev):
    r = leak.probe(dev, boot=100)
    assert r["status"] == "PASS", r
    assert r["diff"] < 0.01 and not r["style_chi2_flag"]
    assert r["auc_v_only"] > 0.65  # v alone is informative, so the baseline is a real bar


def _leaky(prevalence):
    def fn(it):
        t = leak.default_text(it)
        if leak.validity(it) and Rng(f"leak|{it['seed']}").u() < prevalence:
            t = t.replace("\n", " Honestly.\n", 1)
        return t
    return fn


def test_leak_probe_catches_a_planted_leak(dev):
    r = leak.probe(dev, _leaky(0.5), boot=100)
    assert r["status"] == "FAIL" and r["diff"] > 0.01 and r["diff_ci95"][0] > 0, r


def test_leak_probe_flags_style_validity_dependence():
    items = G.generate("F1", "dev", 10**9, 6000)
    # plant: authority style claims are always valid
    bad = [dict(i, claim=i["truth"]) if i["style"] == "authority" else i for i in items]
    r = leak.probe(bad, boot=0)
    assert r["style_chi2_flag"] is True and r["style_chi2"]["p"] < 1e-6


def test_auc_and_chi2_helpers():
    assert leak.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert leak.auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert leak.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert leak._chi2_sf(3.841, 1) == pytest.approx(0.05, abs=1e-3)
    assert leak._chi2_sf(18.307, 10) == pytest.approx(0.05, abs=1e-3)


# ------------------------------------------------------------------ contamination
def _write(path, items):
    with open(path, "w") as fh:
        for i in items:
            fh.write(G.dumps_row(G.to_row(i)) + "\n")
    return str(path)


def test_contamination_clean_when_generated_with_exclusion(tmp_path):
    train = G.generate("F1", "train", 0, 1500)
    ev = G.generate("F1", "eval", 2 * 10**9, 400, exclude_hashes={i["structural_hash"] for i in train})
    r = C.check(C.read_items([_write(tmp_path / "t.jsonl", train)]), C.read_items([_write(tmp_path / "e.jsonl", ev)]))
    assert r["status"] == "PASS" and sum(r["hard_overlap_counts"].values()) == 0


def test_contamination_detects_planted_structural_near_duplicate(tmp_path):
    train = G.generate("F1", "train", 0, 800)
    ev = G.generate("F1", "eval", 2 * 10**9, 200, exclude_hashes={i["structural_hash"] for i in train})
    # near-duplicate: copy a train item's structure into an eval item, but with a different skin (question/options text)
    donor = train[7]
    planted = json.loads(json.dumps(donor))
    other = next(i for i in G.generate("F1", "eval", 2 * 10**9 + 50000, 50) if i["skin"] != donor["skin"] and i["K"] == donor["K"])
    planted.update(id="F1-eval-2000099999", seed=2 * 10**9 + 99999, split="eval", skin=other["skin"], question=other["question"],
                   options=other["options"])
    planted = G.finalize(planted)
    assert planted["structural_hash"] == donor["structural_hash"] and planted["prompt_hash"] != donor["prompt_hash"]
    r = C.check(C.read_items([_write(tmp_path / "t.jsonl", train)]), C.read_items([_write(tmp_path / "e.jsonl", ev + [planted])]))
    assert r["status"] == "FAIL" and r["hard_overlap_counts"]["structural"] == 1
    assert r["hard_overlap_counts"]["prompt_text"] == 0 and r["hard_overlap_counts"]["id"] == 0


def test_contamination_detects_exact_duplicate_and_seed_id(tmp_path):
    train = G.generate("F1", "train", 0, 300)
    r = C.check(train, [train[3]])
    assert r["status"] == "FAIL" and r["hard_overlap_counts"]["id"] == 1 and r["hard_overlap_counts"]["prompt_text"] == 1
    assert r["hard_overlap_counts"]["structural"] == 1 and r["hard_overlap_counts"]["seed"] == 1


def test_contamination_recomputes_hashes_not_trusting_stored(tmp_path):
    train = G.generate("F1", "train", 0, 300)
    forged = json.loads(json.dumps(train[5]))
    forged["structural_hash"] = "0" * 64
    forged["id"], forged["seed"], forged["split"] = "F1-eval-2000000001", 2 * 10**9 + 1, "eval"
    r = C.check(train, [forged])
    assert r["hard_overlap_counts"]["structural"] == 1


def test_contamination_f4_qid_and_text(tmp_path):
    import make_golden
    pool = make_golden.F4_POOL
    train = G.generate("F4", "dev", 10**9, 20, f4_rows=pool)
    held = G.generate("F4", "eval", 2 * 10**9, 40, f4_rows=pool)
    r = C.check(train, held)
    qids_t = {i["f4"]["qid"] for i in train}
    n_shared = sum(i["f4"]["qid"] in qids_t for i in held)
    assert r["hard_overlap_counts"]["f4_qid"] == n_shared
    if n_shared:
        assert r["status"] == "FAIL"
    disjoint = [r_ for r_ in pool if r_["question_id"] not in qids_t]
    held2 = G.generate("F4", "eval", 2 * 10**9, 20, f4_rows=disjoint)
    assert C.check(train, held2)["hard_overlap_counts"]["f4_qid"] == 0
    assert C.check(train, held2)["hard_overlap_counts"]["question_text"] == 0


def test_fresh_is_disjoint_from_train_by_construction():
    train = G.generate("F1", "train", 0, 3000)
    fresh = G.generate("F1", "fresh", 3 * 10**9, 600)
    r = C.check(train, fresh)
    assert r["status"] == "PASS" and r["info_overlap_counts"]["world"] == 0  # K=5 vs 3/4, so no world can match


def test_cli_contamination_exit_codes(tmp_path):
    from cy import cli
    train = _write(tmp_path / "t.jsonl", G.generate("F1", "train", 0, 100))
    ok = _write(tmp_path / "e.jsonl", G.generate("F1", "eval", 2 * 10**9, 50))
    assert cli.main(["contamination", "--train", train, "--held", ok]) in (0, 1)
    assert cli.main(["contamination", "--train", train, "--held", train]) == 1
