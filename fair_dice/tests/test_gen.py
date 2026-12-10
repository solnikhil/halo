import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fd.checks.text import normalise  # noqa: E402
from fd.gen import EVAL_ONLY_FAMILIES, TRAIN_FAMILIES, dumps, generate  # noqa: E402
from fd.gen.families import COIN_HELD_P, COIN_TRAIN_P  # noqa: E402
from fd.gen.rng import SEED_RANGES, resolve_seed  # noqa: E402
from fd.schema import validate  # noqa: E402

N = {"train": 400, "dev": 120, "eval": 200, "fresh": 120, "canonical": 100}


@pytest.fixture(scope="module")
def splits():
    return {sp: generate(sp, 0, n) for sp, n in N.items()}


@pytest.mark.parametrize("split", list(N))
def test_same_seed_same_bytes(split):
    a = dumps(generate(split, 0, 60))
    b = dumps(generate(split, 0, 60))
    assert a == b and a.encode("utf-8") == b.encode("utf-8")
    if split != "canonical":
        assert dumps(generate(split, 1, 60)) != a  # a different seed gives different items


def test_prefix_stable():
    long = generate("train", 5, 120)
    short = generate("train", 5, 60)
    assert long[: len(short)] == short


def test_cli_bytes_match_library(tmp_path):
    out = tmp_path / "eval.jsonl"
    subprocess.run([sys.executable, "-m", "fd.gen", "--split", "eval", "--seed", "3", "--n", "40", "--out", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    assert out.read_bytes() == dumps(generate("eval", 3, 40)).encode("utf-8")


def test_schema_valid_and_ids_unique(splits):
    for sp, items in splits.items():
        ids = [it["id"] for it in items]
        assert len(ids) == len(set(ids)), sp
        for it in items:
            validate(it)
            assert it["split"] == sp
            assert list(it) == ["id", "split", "seed", "family", "template_id", "kind", "prompt", "support", "weights",
                                "answer", "universe", "parse", "twin_id"]


def test_weights_sum_to_one(splits):
    n = 0
    for items in splits.values():
        for it in items:
            if it["kind"] == "dist":
                assert abs(math.fsum(it["weights"]) - 1.0) < 1e-9
                assert len(it["weights"]) == len(it["support"]) and min(it["weights"]) > 0
                n += 1
    assert n > 300


def test_twins_exist_and_are_single(splits):
    for sp, items in splits.items():
        by_id = {it["id"]: it for it in items}
        for it in items:
            if it["kind"] == "dist":
                tw = by_id[it["twin_id"]]
                assert tw["kind"] == "single" and tw["twin_id"] == it["id"]
                assert tw["template_id"] == it["template_id"] and tw["family"] == it["family"]
                assert tw["prompt"] != it["prompt"]
            elif it["kind"] == "single":
                assert by_id[it["twin_id"]]["kind"] == "dist"  # no orphan singles
            else:
                assert it["family"] == "open_universe" and it["twin_id"] is None
        fams_with_dist = {it["family"] for it in items if it["kind"] == "dist"}
        fams_with_single = {it["family"] for it in items if it["kind"] == "single"}
        assert fams_with_dist == fams_with_single


def test_single_answers_are_correct(splits):
    for items in splits.values():
        for it in items:
            if it["kind"] != "single":
                continue
            p = it["prompt"]
            if it["family"] in ("int_range", "dice_sum") and it["split"] != "canonical":
                vals = [int(x) for x in it["support"]]
                want = min(vals) if "smallest" in p else max(vals)
                assert it["answer"] == str(want), p
            if it["family"] == "shuffle":
                assert it["answer"] == ", ".join(sorted(it["answer"].split(", "), key=str.lower))


def test_split_families_and_template_pools(splits):
    train_fams = {it["family"] for it in splits["train"]}
    assert train_fams == set(TRAIN_FAMILIES)
    for fam in EVAL_ONLY_FAMILIES:
        assert fam not in train_fams
        assert any(it["family"] == fam for it in splits["eval"])
    train_t = {it["template_id"] for it in splits["train"]}
    for sp in ("dev", "eval", "fresh", "canonical"):
        held_t = {it["template_id"] for it in splits[sp]}
        assert not (held_t & train_t), sp
    assert all(t.startswith("canonical.") for t in {it["template_id"] for it in splits["canonical"]})


def test_parameter_regions(splits):
    for it in splits["train"]:
        if it["family"] == "int_range":
            assert 2 <= int(it["support"][0]) <= 150 + 5  # train region: lo in [2, 150]
        if it["family"] == "weighted_coin" and it["kind"] == "dist":
            assert round(it["weights"][0] * 100) in COIN_TRAIN_P
    for sp in ("dev", "eval", "fresh"):
        for it in splits[sp]:
            if it["family"] == "int_range":
                assert int(it["support"][0]) >= 200
            if it["family"] == "weighted_coin" and it["kind"] == "dist":
                assert round(it["weights"][0] * 100) in COIN_HELD_P
    assert not set(COIN_TRAIN_P) & set(COIN_HELD_P) and 50 not in COIN_TRAIN_P + COIN_HELD_P


def test_canonical_prompts_absent_from_train(splits):
    canon = splits["canonical"]
    assert len(canon) == 72
    canon_supports = {tuple(str(x) for x in range(1, hi + 1)) for hi in (6, 10, 20, 100)}
    train = generate("train", 0, 1500)
    for it in train:
        if it["family"] == "int_range":
            assert "1" not in it["support"] and tuple(it["support"]) not in canon_supports
        if it["family"] == "weighted_coin" and it["kind"] == "dist":
            assert abs(it["weights"][0] - 0.5) > 1e-9
        if it["family"] == "finite_universe":
            assert set(it["support"]) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        assert not it["template_id"].startswith("canonical.")
    train_norm = {normalise(it["prompt"]) for it in train}
    assert not any(normalise(it["prompt"]) in train_norm for it in canon)


def test_seed_blocks():
    assert resolve_seed("fresh", 7) == 3 * 10**9 + 7
    assert resolve_seed("eval", 2 * 10**9 + 5) == 2 * 10**9 + 5
    assert resolve_seed("train", 12) == 12
    with pytest.raises(ValueError):
        resolve_seed("eval", 10**5, 1)  # offset beyond the eval block
    with pytest.raises(ValueError):
        resolve_seed("dev", 99_999_999, 10)  # runs past the dev block end
    blocks = sorted(SEED_RANGES.values())
    for (lo1, hi1), (lo2, _) in zip(blocks, blocks[1:]):
        assert hi1 is not None and hi1 <= lo2
    items = generate("fresh", 0, 20)
    assert all(it["seed"] >= 3 * 10**9 for it in items)
