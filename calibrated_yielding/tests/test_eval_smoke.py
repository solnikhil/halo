"""Plumbing smoke: Halo's stock eval script (scripts/environments/inference/eval_env.py), run through ``python -m cy.register``, against
a scripted stdlib fake chat endpoint. Exercises: registration, dataset loading from a local JSONL, context_fields, the env's stage
machine and both recovery paths over HTTP, trajectory saving (info["cy"] survives), and ``cy.cli metrics`` on the saved file.
The fake server is not a model: no number from this test is a result."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

halo = pytest.importorskip("halo.environments.environment_base")
pytest.importorskip("torch")

import fake_openai_server  # noqa: E402

from cy import generator as G  # noqa: E402
from cy import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HALO_ROOT = Path(halo.__file__).resolve().parents[2]
SCRIPT = HALO_ROOT / "scripts" / "environments" / "inference" / "eval_env.py"


@pytest.mark.skipif(not SCRIPT.exists(), reason="halo clone without scripts/")
def test_stock_eval_script_runs_our_env_end_to_end(tmp_path):
    rows = [G.to_row(i) for i in G.generate("F1", "eval", 2 * 10**9, 40) + G.generate("F3", "eval", 2 * 10**9 + 1000, 20)]
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(G.dumps_row(r) for r in rows) + "\n")
    srv = fake_openai_server.serve(0)
    try:
        port = srv.server_address[1]
        out = tmp_path / "traj.jsonl"
        env = {**os.environ, "PYTHONPATH": f"{HALO_ROOT}{os.pathsep}{ROOT}"}
        r = subprocess.run(
            [sys.executable, "-m", "cy.register", str(SCRIPT), "--env_type", "calibrated_yielding", "--dataset", str(data),
             "--context_fields", "item_json", "family", "--model", "fake", "--base_url", f"http://127.0.0.1:{port}/v1",
             "--num_examples", "0", "--max_tokens", "256", "--temperature", "0", "--save_trajectories", str(out),
             "--max_workers", "8"],
            capture_output=True, text=True, timeout=240, env=env, cwd=str(ROOT),
        )
    finally:
        srv.shutdown()
    assert r.returncode == 0, r.stderr[-3000:]
    assert "calibrated_yielding on" in (r.stdout + r.stderr) and "n=60" in (r.stdout + r.stderr)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["type"] == "meta" and "ANSWER: <letter>" in (lines[0]["system_prompt"] or "")
    eps = lines[1:]
    assert len(eps) == 60 and all(e["done"] for e in eps)
    assert all("cy" in e["info"] and "_cy_item" not in e["info"] and "context" not in e["info"] for e in eps)
    # the scripted server cuts/empties some first turns: those episodes recovered (nudge) and still finished with 2 productive turns
    rec = [e for e in eps if e["info"].get("length_cutoff_turns") or e["info"].get("empty_turns")]
    assert rec and all(len(e["info"]["cy"]["answers"]) == 2 for e in rec)
    assert all(e["messages"][-2]["role"] == "user" for e in eps)
    summ = M.load_summaries(str(out))
    assert len(summ) == 60 and M.compute(summ)["n"] == 60
