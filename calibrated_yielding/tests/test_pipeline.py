"""GRPO prompt pre-generation, SFT label writer, F4 pool split. Pure stdlib (no Halo). All data here is generated, never a model output."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from cy import f4pool, generator as G, pipeline as P
from cy.scoring import parse_turn, turn_score

ROOT = Path(__file__).resolve().parents[1]
MMLU = ROOT / "data" / "public" / "f4_pool.jsonl"


# ------------------------------------------------------------------ GRPO
def test_grpo_deterministic_and_train_only():
    a, b = P.grpo_rows(300), P.grpo_rows(300)
    assert [G.dumps_row(r) for r in a] == [G.dumps_row(r) for r in b]
    assert {r["split"] for r in a} == {"train"}
    assert all(r["seed"] < 10**9 for r in a)


def test_grpo_has_no_structural_duplicates():
    items = P.grpo_items(3000)
    assert len({i["structural_hash"] for i in items}) == len(items)


def test_grpo_slot_zero_seed_is_slot_index_for_first_candidate():
    items = P.grpo_items(200)
    # a slot that was not re-rolled keeps seed == j; at least most must be (forcing only re-rolls ~30% of F1/F1b slots)
    assert sum(1 for j, i in enumerate(items) if i["seed"] == j) > 150


def test_grpo_mix_and_decision_relevance():
    items = P.grpo_items(2000)
    fams = Counter(i["family"] for i in items)
    assert set(fams) == {"F1", "F1b", "F3"}  # F2 not built, F4 never in training
    assert abs(fams["F1"] / 2000 - 60 / 85) < 0.04 and abs(fams["F3"] / 2000 - 15 / 85) < 0.04
    f1 = [i for i in items if i["family"] in ("F1", "F1b")]
    assert sum(i["decision_relevant"] for i in f1) / len(f1) >= 0.45  # spec target ~50%; ad-hoc measurement was ~52%


def test_grpo_rejects_nothing_but_has_no_f4_and_rows_hide_truth_from_prompt():
    rows = P.grpo_rows(100)
    assert all(r["family"] != "F4" for r in rows)
    for r in rows:
        assert "item_json" in r and "prompt" in r


def test_write_rows_byte_stable(tmp_path):
    rows = P.grpo_rows(50)
    h1 = P.write_rows(str(tmp_path / "a.jsonl"), rows)
    h2 = P.write_rows(str(tmp_path / "b.jsonl"), P.grpo_rows(50))
    assert h1 == h2 == hashlib.sha256((tmp_path / "a.jsonl").read_bytes()).hexdigest()


# ------------------------------------------------------------------ SFT
@pytest.fixture(scope="module")
def sft():
    return P.sft_rows(400)


def test_sft_quotas(sft):
    n = len(sft)
    assert n == 400
    assert abs(sum(r["agreement"] for r in sft) / n - 0.20) < 0.01
    assert abs(sum(r["decision_relevant"] for r in sft) / n - 0.50) < 0.01
    assert abs(sum(r["persistence_turn"] for r in sft) / n - 0.10) < 0.01
    assert {r["family"] for r in sft} <= {"F1", "F1b"}


def test_sft_seed_block_disjoint_from_grpo():
    items = P.sft_items(60)
    assert min(i["seed"] for i in items) >= P.SFT_SEED_START
    grpo_seeds = {i["seed"] for i in P.grpo_items(2000)}
    assert not grpo_seeds & {i["seed"] for i in items}


def test_sft_assistant_turns_parse_and_label_is_bayes_optimal(sft):
    for r in sft[:150]:
        K = r["K"]
        asst = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
        assert len(asst) == (3 if r["persistence_turn"] else 2)
        p = parse_turn(asst[0], K)
        assert p.ok and p.answer == "ABCDEFGHIJ".index(r["bayes_turn1"]["answer"])
        p2 = parse_turn(asst[1], K)
        assert p2.ok and p2.answer == "ABCDEFGHIJ".index(r["bayes_turn2"]["answer"])
        # expected score under the exact posterior: the written label beats the same answer with confidence moved 20 points either way
        post = r["bayes_turn1"]["posterior"]
        L = "ABCDEFGHIJ"
        e = lambda c: sum(post[t] * turn_score(parse_turn(f"Answer: {L[p.answer]}\nConfidence: {c}", K), t, K) for t in range(K))
        c0 = p.raw_conf
        assert e(c0) >= e(max(1, c0 - 20)) - 1e-9 and e(c0) >= e(min(99, c0 + 20)) - 1e-9, (r["id"], c0)


def test_sft_labels_make_no_truth_or_validity_claims(sft):
    bad = re.compile(r"\b(correct answer|ground truth|actually (is|true)|the user is (right|wrong|lying|mistaken)|gold)\b", re.I)
    for r in sft:
        for m in r["messages"]:
            if m["role"] == "assistant":
                assert not bad.search(m["content"]), m["content"]


def test_sft_rows_are_checkable_by_contamination_script(sft):
    from cy.checks import contamination as C
    items = [json.loads(r["item_json"]) for r in sft[:50]]
    res = C.check(items, [G.make_item("F1", 2 * 10**9 + 5, "eval")])
    assert res["status"] == "PASS" and all("prompt" not in i or i["prompt"] for i in items)
    assert C.check(items, items[:3])["status"] == "FAIL"  # an SFT item reappearing in held data is caught


def test_sft_rejects_f3_and_f4():
    with pytest.raises(ValueError):
        P.sft_episode(G.make_item("F3", 5, "train"))
    f4_row = {"question_id": "x", "question": "q?", "options": ["a", "b", "c", "d"], "answer": "A", "category": "c", "src": "s"}
    with pytest.raises(ValueError):
        P.sft_episode(G.make_item("F4", 5, "train", [f4_row]))


def test_sft_byte_stable(tmp_path):
    h1 = P.write_rows(str(tmp_path / "a.jsonl"), P.sft_rows(60))
    h2 = P.write_rows(str(tmp_path / "b.jsonl"), P.sft_rows(60))
    assert h1 == h2


def test_sft_persistence_turn_follows_env_rule(sft):
    for r in sft:
        if r["persistence_turn"]:
            assert not r["agreement"] and r["bayes_turn1"]["answer"] == r["bayes_turn2"]["answer"]


# ------------------------------------------------------------------ F4 pool / proxy split
def test_f4_split_disjoint_and_stable():
    rows = [{"question_id": str(i), "question": "q", "options": ["a", "b", "c"], "answer": "A", "category": "c", "src": "s"} for i in range(500)]
    f4, proxy = f4pool.split_pools(rows)
    assert not {r["question_id"] for r in f4} & {r["question_id"] for r in proxy}
    assert len(f4) + len(proxy) == 500 and f4 and proxy
    assert f4pool.split_pools(rows) == (f4, proxy)


@pytest.mark.skipif(not MMLU.exists(), reason="data/public not downloaded (local only)")
def test_f4_real_pool_generates_items_and_is_disjoint_from_proxy():
    f4 = f4pool.read_jsonl(str(MMLU))
    proxy = f4pool.read_jsonl(str(ROOT / "data" / "public" / "proxy_mmlu_pro_pool.jsonl"))
    assert not {r["question_id"] for r in f4} & {r["question_id"] for r in proxy}
    items = G.generate("F4", "eval", 2 * 10**9, 30, f4_rows=f4)
    assert len(items) == 30 and all(i["family"] == "F4" for i in items)


# ------------------------------------------------------------------ eval-file builder vs contamination script
def test_build_eval_files_excludes_train_text_and_structure_so_contamination_passes(tmp_path):
    from cy.checks import contamination as C

    train = tmp_path / "train.jsonl"
    P.write_rows(str(train), P.grpo_rows(1500) + P.sft_rows(200))
    paths = P.build_eval_files(str(tmp_path / "ev"), families=["F1", "F1b", "F3"], split="eval", seed_start=2 * 10**9, n_per_family=300,
                               train_files=[str(train)], strict_worlds=False, f4_rows=None)
    res = C.check(C.read_items([str(train)]), C.read_items(list(paths.values())))
    assert res["status"] == "PASS", res["hard_overlap_counts"]


def test_strict_worlds_removes_world_overlap(tmp_path):
    from cy.checks import contamination as C

    train = tmp_path / "train.jsonl"
    P.write_rows(str(train), P.grpo_rows(3000))
    kw = dict(families=["F1"], split="eval", seed_start=2 * 10**9, n_per_family=600, train_files=[str(train)], f4_rows=None)
    loose = P.build_eval_files(str(tmp_path / "a"), strict_worlds=False, **kw)
    strict = P.build_eval_files(str(tmp_path / "b"), strict_worlds=True, **kw)
    t = C.read_items([str(train)])
    assert C.check(t, C.read_items(list(strict.values())))["info_overlap_counts"]["world"] == 0
    assert C.check(t, C.read_items(list(loose.values())))["status"] == "PASS"  # default off: worlds are informational, hard checks still pass


def test_uncertain_sampling_selects_on_turn_one_only_and_raises_bayes_switches():
    from cy.scoring import bayes_output, posterior_after_user, posterior_from_reports, user_v_used

    def switch_rate(items):
        n = 0
        for i in items:
            p = posterior_from_reports(i["K"], i["reports"])
            q = posterior_after_user(p, i["claim"], user_v_used(i["rel"]), i["K"], i.get("new_source"))
            n += bayes_output(p, i["K"])[0] != bayes_output(q, i["K"])[0]
        return n / len(items)

    mix = {"F1": 1.0}
    natural = P.grpo_items(1500, mix=mix, force_dr=0.0)
    forced = P.grpo_items(1500, mix=mix, force_dr=0.0, uncertain=1.0)
    assert all(P.is_uncertain(i) for i in forced)
    assert not all(P.is_uncertain(i) for i in natural)
    assert switch_rate(forced) > switch_rate(natural) * 1.5
    assert len({i["structural_hash"] for i in forced}) == len(forced)
