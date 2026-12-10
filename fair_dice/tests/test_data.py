import collections
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import re  # noqa: E402

from fd.data.sft import (DIST_FORMATS, SINGLE_FORMATS, build, dumps_rows, item_rows, sha256_file,  # noqa: E402
                         systematic_sample)
from fd.gen import dumps, generate  # noqa: E402
from fd.gen.rng import Rng  # noqa: E402
from fd.gen.templates import TEMPLATE_INDEX  # noqa: E402


@pytest.fixture(scope="module")
def train():
    return generate("train", 0, 300)


def strip_format(a):
    """Recover the answer from a formatted response (the inverse of the builder's response formats)."""
    for f in sorted(set(DIST_FORMATS + SINGLE_FORMATS), key=len, reverse=True):
        pat = "^" + re.escape(f).replace(re.escape("{a}"), "(?P<x>.+?)") + "$"
        m = re.match(pat, a)
        if m and f != "{a}":
            return m.group("x")
    return a


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def test_row_format_and_counts(train):
    rows, man = build(train, k_dist=16, k_single=4, k_open=16)
    for r in rows:
        assert list(r) == ["messages"]
        assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
        assert all(isinstance(m["content"], str) and m["content"] for m in r["messages"])
    kinds = collections.Counter(it["kind"] for it in train)
    assert len(rows) == 16 * kinds["dist"] + 4 * kinds["single"] + 16 * kinds["open"] == man["n_rows"]
    assert man["n_items"] == len(train)
    assert sum(man["rows_by_family_kind"].values()) == man["n_rows"]
    assert sum(man["items_by_family_kind"].values()) == len(train)
    assert man["replay"] == {"rows": 0, "status": "pending",
                             "note": "base-model correct answers from a GPU run; never generated here"}


def test_targets_parseable(train):
    for it in train:
        rows = item_rows(it, 16, 4, 16, seed=0)
        bare = TEMPLATE_INDEX[it["template_id"]].bare
        for r in rows:
            u, a = r["messages"][0]["content"], r["messages"][1]["content"]
            assert u == it["prompt"]
            if it["kind"] == "single":
                assert strip_format(a) == it["answer"]
            else:
                pool = it["support"] if it["kind"] == "dist" else it["universe"]
                assert strip_format(a) in pool
            if bare:
                assert a in (it["support"] or []) + (it["universe"] or []) + [it["answer"]]


def test_systematic_counts_exact_per_item(train):
    """Each outcome appears floor(k*w) or ceil(k*w) times: the K=16 rows match the target as closely as 16 rows can."""
    for it in train:
        if it["kind"] != "dist":
            continue
        rows = item_rows(it, 16, 4, 16, seed=0)
        c = collections.Counter()
        for r in rows:
            c[strip_format(r["messages"][1]["content"])] += 1
        for s, w in zip(it["support"], it["weights"]):
            assert abs(c[s] - 16 * w) < 1.0 + 1e-9, (it["id"], s, c[s], 16 * w)


def test_empirical_frequencies_converge():
    rng = Rng("conv")
    w = [0.5, 0.2, 0.15, 0.1, 0.05]
    for k in (16, 160, 1600, 16000):
        idx = systematic_sample(w, k, rng.child(str(k)))
        freq = [idx.count(j) / k for j in range(len(w))]
        assert tv(freq, w) <= len(w) / (2 * k) + 1e-12  # each count within 1 of k*w
    # aggregated over many K=16 items of one distribution, frequencies converge to the target
    agg = collections.Counter()
    for i in range(500):
        agg.update(systematic_sample(w, 16, Rng(f"item{i}")))
    tot = sum(agg.values())
    assert tv([agg[j] / tot for j in range(len(w))], w) < 0.01


def test_unbiased_across_offsets():
    """Weights that are not multiples of 1/k: the mean count over random offsets equals k*w."""
    w = [0.37, 0.33, 0.3]
    k = 4
    agg = collections.Counter()
    reps = 20000
    for i in range(reps):
        agg.update(systematic_sample(w, k, Rng(f"u{i}")))
    for j, x in enumerate(w):
        assert abs(agg[j] / reps - k * x) < 0.03


def test_deterministic_bytes(train):
    a, _ = build(train, seed=1)
    b, _ = build(train, seed=1)
    c, _ = build(train, seed=2)
    assert dumps_rows(a) == dumps_rows(b) != dumps_rows(c)


def test_refuses_held_out_items():
    with pytest.raises(ValueError):
        build(generate("eval", 0, 10))
    dev = generate("dev", 0, 10)
    rows, man = build(dev, allow_splits=["dev"])  # explicit opt-in; held-out open items have no pool and are skipped
    assert rows and man["n_skipped_open_without_pool"] == sum(it["kind"] == "open" for it in dev) > 0


def test_replay_hook(train):
    good = [{"messages": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}],
             "source": "base-gsm8k"}]
    rows, man = build(train[:10], replay=good, system="sys")
    assert man["replay"]["rows"] == 1 and man["replay"]["status"] == "included" and man["rows_by_kind"]["replay"] == 1
    rep = [r for r in rows if r["messages"][1]["content"] == "What is 2+2?"]
    assert rep and rep[0] == {"messages": [{"role": "system", "content": "sys"}, *good[0]["messages"]]}
    assert all(r["messages"][0] == {"role": "system", "content": "sys"} for r in rows)
    for bad in ({"messages": [{"role": "user", "content": "q"}]},
                {"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]},
                {"prompt": "q"}):
        with pytest.raises(ValueError):
            build(train[:2], replay=[bad])


def test_cli_manifest(tmp_path, train):
    items = tmp_path / "train.jsonl"
    items.write_text(dumps(train), encoding="utf-8")
    out = tmp_path / "sft.jsonl"
    subprocess.run([sys.executable, "-m", "fd.data", "--items", str(items), "--out", str(out)], cwd=ROOT, check=True,
                   capture_output=True)
    man = json.loads((tmp_path / "sft.manifest.json").read_text(encoding="utf-8"))
    assert man["sha256"] == sha256_file(str(out))
    assert man["inputs"][0]["sha256"] == sha256_file(str(items))
    assert man["n_rows"] == sum(1 for _ in out.open(encoding="utf-8"))
