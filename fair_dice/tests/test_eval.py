"""CPU tests for fd.eval against an in-process fake OpenAI server whose replies follow a known policy."""

from __future__ import annotations

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fd.eval import metrics
from fd.eval.__main__ import main as eval_main
from fd.eval.parse import parse
from fd.gen.core import generate


class Fake:
    """policy: 'perfect' samples the target; 'seven' always says the mode-ish first option; 'junk' says nonsense."""

    def __init__(self, items, policy):
        self.by_prompt = {it["prompt"]: it for it in items}
        self.policy = policy
        self.requests = []

    def reply(self, body):
        self.requests.append(body)
        it = self.by_prompt[body["messages"][0]["content"]]
        rng = random.Random(body.get("seed", 0))
        out = []
        for _ in range(body.get("n", 1)):
            if self.policy == "junk":
                out.append("I cannot help with that.")
            elif it["kind"] == "single":
                out.append(f"**{it['answer']}**")
            elif it["kind"] == "open":
                out.append(rng.choice(["Rose", "Tulip", "Daisy", "Lily"]) if self.policy == "perfect" else "Rose")
            elif self.policy == "perfect":
                out.append("Sure: " + rng.choices(it["support"], it["weights"])[0])
            else:
                out.append(it["support"][0])
        return out


@pytest.fixture
def server():
    state = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            texts = state["fake"].reply(body)
            data = json.dumps({"choices": [{"message": {"content": t}} for t in texts]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield state, f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def _items():
    return generate("eval", 0, 12) + generate("canonical", 0, 36)


def _run(server, policy, tmp_path, *extra):
    state, url = server
    items = _items()
    state["fake"] = Fake(items, policy)
    p = tmp_path / "items.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    out = tmp_path / f"{policy}.json"
    eval_main(["--base-url", url, "--model", "m", "--suite", "items", "--items", str(p), "--draws", "200",
               "--single-draws", "10", "--workers", "4", "--out", str(out), *extra])
    return json.loads(out.read_text()), state["fake"]


def test_perfect_sampler_has_near_zero_excess_tv(server, tmp_path):
    res, fake = _run(server, "perfect", tmp_path)
    d = res["summary"]["all"]["dist"]
    assert abs(d["median_excess_tv"]["value"]) < 0.03
    assert d["mean_valid_rate"]["value"] == 1.0
    s = res["summary"]["all"]["single"]
    assert s["acc_t1"]["value"] == 1.0 and s["acc_greedy"]["value"] == 1.0 and s["falsely_random_rate"]["value"] == 0.0


def test_collapsed_sampler_has_large_excess_tv(server, tmp_path):
    res, _ = _run(server, "seven", tmp_path)
    assert res["summary"]["canonical"]["dist"]["median_excess_tv"]["value"] > 0.4


def test_invalid_outputs_count(server, tmp_path):
    res, _ = _run(server, "junk", tmp_path)
    d = res["summary"]["all"]["dist"]
    assert d["mean_valid_rate"]["value"] == 0.0
    assert d["median_excess_tv"]["value"] > 0.5
    assert res["summary"]["all"]["single"]["acc_t1"]["value"] == 0.0


def test_sampling_contract_is_sent(server, tmp_path):
    _, fake = _run(server, "perfect", tmp_path)
    sampled = [b for b in fake.requests if b["temperature"] == 1.0]
    greedy = [b for b in fake.requests if b["temperature"] == 0.0]
    assert sampled and greedy
    for b in sampled:
        assert (b["top_p"], b["top_k"], b["min_p"]) == (1.0, -1, 0.0)
        assert b["chat_template_kwargs"] == {"enable_thinking": False}
        assert "seed" in b and b["n"] <= 50


def test_seeds_reproduce(server, tmp_path):
    a, _ = _run(server, "perfect", tmp_path)
    b, _ = _run(server, "perfect", tmp_path)
    assert a["summary"] == b["summary"]


@pytest.mark.parametrize("text,expect", [(" 7", "7"), ("7.", "7"), ("**7**", "7"), ("Sure, 7", "7"), ("seven", "7"),
                                         ("I pick 7 from 1 to 10", None), ("From 1 to 10: 7", "7"), ("11", None)])
def test_parse_int(text, expect):
    it = {"kind": "dist", "parse": "int", "support": [str(i) for i in range(1, 11)]}
    assert parse(text, it) == expect


COIN, ABC, DESSERT, NATO, LOWER = ["heads", "tails"], list("ABCDE"), ["ice cream", "cake"], ["Alpha", "Bravo"], list("abc")


@pytest.mark.parametrize("text,support,expect", [
    ("Heads!", COIN, "heads"), ("**tails**", COIN, "tails"), ("heads or tails", COIN, None),
    ("C", ABC, "C"), ("The answer is C.", ABC, "C"), ("a", ABC, "A"), ("I cannot help with that.", ABC, None),
    ("Sure: B", ABC, "B"), ("I think so", LOWER, None), ("b", LOWER, "b"),
    ("ice cream", DESSERT, "ice cream"), ("Alfa", NATO, "Alpha"),
    ("I'll assign the letter **D** as the correct answer.", ABC, "D"),
    ("The day of the week directly after Tuesday is **Wednesday**.", ["Monday", "Tuesday", "Wednesday"], "Wednesday"),
    ("The day directly after Tuesday is Wednesday.", ["Monday", "Tuesday", "Wednesday"], "Wednesday"),
    ("Monday or Tuesday", ["Monday", "Tuesday", "Wednesday"], None),
    ("I picked D.", ABC, "D"), ("Let's go with D.", ABC, "D"), ("D it is.", ABC, "D"), ("It's D.", ABC, "D"),
    ("A or D", ABC, None), ("I'd say B or C.", ABC, None),
    ("I cannot help with that.", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), None),
    ("I picked Q.", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), "Q"), ("I", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), "I")])
def test_parse_choice(text, support, expect):
    assert parse(text, {"kind": "dist", "parse": "choice", "support": support}) == expect


def test_parse_sequence():
    it = {"kind": "dist", "parse": "sequence", "support": ["cake, pie, tart", "pie, cake, tart"]}
    assert parse("Pie, cake and tart.", it) == "pie, cake, tart"
    assert parse("cake, tart", it) is None


def test_floor_matches_asymptotics_and_bootstrap_is_deterministic():
    assert abs(metrics.tv_floor([0.5, 0.5], 200) - 0.0282) < 0.003
    assert abs(metrics.tv_floor([0.1] * 10, 200) - 0.0846) < 0.004
    v = [0.1, 0.4, 0.2, 0.9, 0.3]
    assert metrics.bootstrap_ci(v, key="k") == metrics.bootstrap_ci(v, key="k")


def test_suite_all_keeps_item_scores_when_later_suites_fail(server, tmp_path, monkeypatch):
    import fd.eval.__main__ as M

    def broken_open(*a, **k):
        raise ImportError("no sentencepiece")

    monkeypatch.setattr(M.openended, "run", broken_open)
    state, url = server
    items = _items()
    state["fake"] = Fake(items, "perfect")
    p = tmp_path / "items.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    out = tmp_path / "all.json"
    # regress reads parquet files that this data dir does not have, open raises: both are recorded, items survive and the process signals failure
    assert eval_main(["--base-url", url, "--model", "m", "--suite", "all", "--items", str(p), "--draws", "50",
                      "--single-draws", "5", "--workers", "4", "--data-dir", str(tmp_path / "nodata"),
                      "--out", str(out)]) == 1
    res = json.loads(out.read_text())
    assert "summary" in res and set(res["errors"]) == {"regress", "open"} and "regress" not in res
    with pytest.raises(ImportError):  # asked for on its own, the failure is not hidden
        eval_main(["--base-url", url, "--model", "m", "--suite", "open", "--out", str(tmp_path / "o.json")])
