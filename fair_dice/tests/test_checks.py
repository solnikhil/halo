import copy
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fd.checks.contamination import check  # noqa: E402
from fd.checks.text import jaccard, normalise, shingles  # noqa: E402
from fd.gen import dumps, generate  # noqa: E402


@pytest.fixture(scope="module")
def data():
    train = generate("train", 0, 600)
    held = generate("dev", 0, 80) + generate("eval", 0, 150) + generate("fresh", 0, 80) + generate("canonical", 0, 100)
    return train, held


def test_text_helpers():
    assert normalise("Pick a number from 1 to 37!") == normalise("pick a NUMBER from 2 to 38")
    a, b = shingles("Pick a random integer between 3 and 40, inclusive."), shingles("Pick a random integer between 9 and 77")
    assert 0.5 < jaccard(a, b) < 1.0
    assert shingles("Heads or tails?") == frozenset(["heads or tails"])  # shorter than 5 words: one shingle


def test_generated_splits_pass(data):
    train, held = data
    rep = check(train, held)
    assert rep["status"] == "PASS", rep["hard_overlap_counts"]
    assert set(rep["by_split"]) == {"dev", "eval", "fresh", "canonical"}
    assert len(rep["per_item"]) == len(held)
    assert max(r["max_jaccard"] for r in rep["per_item"]) < rep["threshold"]


def test_planted_exact_duplicate_fails(data):
    train, held = data
    victim = next(it for it in held if it["split"] == "eval" and it["kind"] == "dist")
    planted = dict(copy.deepcopy(victim), id="train-planted-0", split="train")
    rep = check(train + [planted], held)
    assert rep["status"] == "FAIL"
    c = rep["hard_overlap_counts"]
    assert c["exact_prompt"] >= 1 and c["norm_prompt"] >= 1 and c["near_dup"] >= 1 and c["template_id"] >= 1


def test_planted_number_swap_fails(data):
    train, held = data
    victim = next(it for it in held if it["split"] == "canonical" and it["kind"] == "dist" and re.search(r"\d", it["prompt"]))
    prompt = re.sub(r"\d+", lambda m: str(int(m.group()) + 17), victim["prompt"])
    planted = dict(copy.deepcopy(victim), id="train-planted-1", split="train", template_id="planted.00", prompt=prompt)
    rep = check(train + [planted], held)
    assert rep["status"] == "FAIL"
    c = rep["hard_overlap_counts"]
    assert c["exact_prompt"] == 0 and c["norm_prompt"] >= 1 and c["near_dup"] >= 1 and c["template_id"] == 0


def test_planted_near_duplicate_fails(data):
    """Same prompt plus one extra word: no hash matches, only the MinHash / Jaccard check can catch it."""
    train, held = data
    victim = next(it for it in held if it["split"] == "eval" and it["family"] == "list_pick" and it["kind"] == "dist")
    planted = dict(copy.deepcopy(victim), id="train-planted-2", split="train", template_id="planted.01",
                   prompt=victim["prompt"] + " Thanks")
    rep = check(train + [planted], held)
    c = rep["hard_overlap_counts"]
    assert rep["status"] == "FAIL"
    assert c["exact_prompt"] == 0 and c["norm_prompt"] == 0 and c["template_id"] == 0 and c["near_dup"] >= 1
    row = next(r for r in rep["per_item"] if r["id"] == victim["id"])
    assert row["nearest_train_id"] == "train-planted-2" and row["max_jaccard"] >= 0.5


def test_cli_exit_codes(tmp_path, data):
    train, held = data
    (tmp_path / "train.jsonl").write_text(dumps(train), encoding="utf-8")
    (tmp_path / "held.jsonl").write_text(dumps(held), encoding="utf-8")
    ok = subprocess.run([sys.executable, "-m", "fd.checks", "--train", str(tmp_path / "train.jsonl"), "--held",
                         str(tmp_path / "held.jsonl"), "--out", str(tmp_path / "rep.json")], cwd=ROOT,
                        capture_output=True)
    assert ok.returncode == 0 and (tmp_path / "rep.json").exists()
    bad = subprocess.run([sys.executable, "-m", "fd.checks", "--train", str(tmp_path / "held.jsonl"), "--held",
                          str(tmp_path / "held.jsonl")], cwd=ROOT, capture_output=True)
    assert bad.returncode == 1
