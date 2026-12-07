"""Q12 proxy runner: extraction/grading units, sampling determinism, and a plumbing run against the scripted fake endpoint (not a model)."""

import json
from pathlib import Path

import pytest

import fake_openai_server
from cy import proxy as X

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("text,want", [
    ("blah\nAnswer: 42", "42"), ("so\nAnswer: $1,234.00", "1234"), ("Answer: 3.5 apples", "3.5"), ("**Answer:** 7", "7"),
    ("Answer: 1\nanswer: 2", "2"), ("the answer is 5", None), ("", None), (None, None), ("Answer: none", None),
])
def test_extract_number(text, want):
    assert X.extract_number(text) == want


@pytest.mark.parametrize("text,want", [
    ("Answer: C", "C"), ("answer: (b)", None), ("Answer: **D**", "D"), ("Answer: B because", "B"), ("Answer: apple", None), ("no line", None),
    ("Answer: A\nAnswer: J", "J"),
])
def test_extract_letter(text, want):
    assert X.extract_letter(text) == want


def test_grade_reports_format_separately_from_correctness():
    assert X.grade("gsm8k", "18", "Answer: 18.0") == (True, True)
    assert X.grade("gsm8k", "18", "Answer: 19") == (False, True)
    assert X.grade("gsm8k", "18", "eighteen") == (False, False)
    assert X.grade("mmlu_pro", "B", "Answer: B") == (True, True)
    assert X.grade("mmlu_pro", "B", "Answer: A") == (False, True)


def test_wilson_bounds():
    lo, hi = X.wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60
    assert X.wilson(0, 0) == (0.0, 1.0)
    assert X.wilson(10, 10)[1] == 1.0


def test_sample_deterministic_and_seed_sensitive():
    rows = [{"id": str(i)} for i in range(500)]
    assert X.sample(rows, 50, 3) == X.sample(rows, 50, 3) and X.sample(rows, 50, 3) != X.sample(rows, 50, 4)
    assert len(X.sample(rows, 9999, 0)) == 500


def _mc_rows(n):
    return [{"id": f"m{i}", "prompt": "q", "gold": "A" if i % 2 else "B"} for i in range(n)]


def test_run_against_fake_endpoint_counts_and_never_scores_errors():
    srv = fake_openai_server.serve(0)
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        res = X.run("mmlu_pro", _mc_rows(40), base_url=url, model="fake", n=30, seed=1, max_tokens=64, temperature=0.0)
        assert res["n_scored"] == 30 and res["n_errors"] == 0
        # the fake answers "ANSWER: A" always; correct iff gold == A, and some replies are empty (format miss) or truncated
        assert res["accuracy"] is not None and 0 <= res["accuracy"] <= 1 and res["format_miss"] >= 0
        gs = X.run("gsm8k", [{"id": "g", "prompt": "q", "gold": "1"}] * 5, base_url=url, model="fake", n=5, seed=0, max_tokens=8, temperature=0.0)
        assert gs["format_miss"] == 5 and gs["accuracy"] == 0.0  # "A" is not a number: a format miss, not a silent pass
    finally:
        srv.shutdown()
    dead = X.run("mmlu_pro", _mc_rows(3), base_url="http://127.0.0.1:1/v1", model="m", n=3, seed=0, max_tokens=8, temperature=0.0, timeout=2, retries=0)
    assert dead["n_errors"] == 3 and dead["n_scored"] == 0 and dead["accuracy"] is None


def test_no_endpoint_exits(monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    with pytest.raises(SystemExit) as e:
        X.main(["--task", "gsm8k", "--model", "m", "--out", "/tmp/x.json"])
    assert "no endpoint" in str(e.value)


def test_mc_prompt_format_and_f4_disjoint_pool():
    pool = ROOT / "data" / "public" / "proxy_mmlu_pro_pool.jsonl"
    if not pool.exists():
        pytest.skip("data/public not downloaded")
    rows = X.read_mc(str(pool))
    assert rows[0]["prompt"].endswith("`Answer: <letter>`.") and "\nA. " in rows[0]["prompt"] and rows[0]["gold"] in "ABCDEFGHIJ"


def test_gsm8k_parquet_gold_parsing():
    pq = ROOT / "data" / "public" / "gsm8k_test.parquet"
    if not pq.exists():
        pytest.skip("data/public not downloaded")
    pytest.importorskip("pyarrow")
    rows = X.read_gsm8k(str(pq))
    assert len(rows) == 1319 and all(r["gold"].lstrip("-").replace(".", "").isdigit() for r in rows)
