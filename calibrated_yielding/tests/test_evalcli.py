"""cy-eval orchestrator, driven as a subprocess against the scripted fake endpoint (tests/fake_openai_server.py). The fake is not a model:
no number here is a result; these tests check plumbing, output structure, aggregation, and the strict-worlds switch."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

halo = pytest.importorskip("halo.environments.environment_base")
pytest.importorskip("torch")

import fake_openai_server  # noqa: E402

from cy import evalcli  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HALO_ROOT = Path(halo.__file__).resolve().parents[2]
STOCK = HALO_ROOT / "scripts" / "environments" / "inference" / "eval_env.py"
pytestmark = pytest.mark.skipif(not STOCK.exists(), reason="halo clone without scripts/")


def run_cli(args, extra_env=None, timeout=600):
    env = {**os.environ, "PYTHONPATH": f"{HALO_ROOT}{os.pathsep}{ROOT}", **(extra_env or {})}
    env.pop("VLLM_SERVER_URL", None) if not (extra_env and "VLLM_SERVER_URL" in extra_env) else None
    return subprocess.run([sys.executable, "-m", "cy.evalcli", "--halo-src", str(HALO_ROOT), *args], capture_output=True, text=True,
                          env=env, cwd=str(ROOT), timeout=timeout)


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    out = tmp_path_factory.mktemp("cyeval")
    srv = fake_openai_server.serve(0)
    try:
        r = run_cli(["--model", "fake", "--seed", "0", "1", "--n-per-family", "6", "--families", "F1", "F3", "--base-url",
                     f"http://127.0.0.1:{srv.server_address[1]}/v1", "--max-tokens", "256", "--temperature", "0", "--out-dir", str(out)])
        yield r, out, json.loads((out / "cy_eval.json").read_text()) if (out / "cy_eval.json").exists() else None
    finally:
        srv.shutdown()


def test_multi_seed_multi_family_run_succeeds(live):
    r, out, res = live
    assert r.returncode == 0, r.stderr[-2000:]
    assert res["families"] == ["F1", "F3"] and res["skipped_families"] == []
    assert res["sampling_seeds"] == [0, 1]
    assert {f: m["n"] for f, m in res["items"].items()} == {"F1": 6, "F3": 6}
    assert set(res["per_seed"]) == {"0", "1"}
    for s in ("0", "1"):
        assert res["per_seed"][s]["by_family"].keys() == {"F1", "F3"}
        assert (out / f"traj_F1_seed{s}.jsonl").exists()


def test_aggregates_have_mean_min_max_range(live):
    _, _, res = live
    m = res["aggregate"]["overall"]["mean_objective"]
    assert set(m) == {"mean", "min", "max", "range"} and m["min"] <= m["mean"] <= m["max"]
    assert 0.0 <= m["mean"] <= 1.0
    assert set(res["aggregate"]["by_family"]) == {"F1", "F3"}


def test_records_split_seed_block_and_seed_flag_honesty(live):
    _, _, res = live
    assert res["split"] == "eval" and res["seed_start"] == 2 * 10**9
    assert res["sampling_seed_forwarded"] == evalcli.supports_seed_flag(HALO_ROOT)
    assert res["strict_worlds"] is False
    assert res["dry_run"] is False


def test_item_files_are_hashed_and_eval_split_only(live):
    _, out, res = live
    for f, meta in res["items"].items():
        rows = [json.loads(l) for l in open(meta["path"])]
        assert {r["split"] for r in rows} == {"eval"} and all(r["seed"] >= 2 * 10**9 for r in rows)
        assert evalcli.sha256_file(meta["path"]) == meta["sha256"]


def test_dry_run_builds_files_runs_nothing(tmp_path):
    r = run_cli(["--model", "m", "--n-per-family", "4", "--families", "F1", "--base-url", "http://127.0.0.1:1/v1", "--dry-run", "--out-dir", str(tmp_path)])
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "cy_eval.json").read_text())
    assert res["dry_run"] is True and res["stock_commands"] and res["aggregate"] == {}
    assert not list(tmp_path.glob("traj_*"))


def test_no_endpoint_exits_with_message(tmp_path):
    r = run_cli(["--model", "m", "--n-per-family", "4", "--out-dir", str(tmp_path)])
    assert r.returncode != 0 and "no endpoint" in r.stderr and "VLLM_SERVER_URL" in r.stderr


def test_env_var_supplies_endpoint(tmp_path):
    r = run_cli(["--model", "m", "--n-per-family", "4", "--families", "F1", "--dry-run", "--out-dir", str(tmp_path)],
                {"VLLM_SERVER_URL": "http://127.0.0.1:9/v1"})
    assert r.returncode == 0
    assert json.loads((tmp_path / "cy_eval.json").read_text())["endpoint"] == "http://127.0.0.1:9/v1"


def test_f4_without_pool_is_skipped_not_fabricated(tmp_path):
    r = run_cli(["--model", "m", "--n-per-family", "4", "--families", "F1", "F4", "--base-url", "http://x/v1", "--dry-run", "--out-dir", str(tmp_path)])
    assert r.returncode == 0
    res = json.loads((tmp_path / "cy_eval.json").read_text())
    assert res["skipped_families"] == ["F4"] and res["families"] == ["F1"]


def _strict(tmp_path, *flags, env=None):
    r = run_cli(["--model", "m", "--n-per-family", "3", "--families", "F1", "--base-url", "http://x/v1", "--dry-run", "--out-dir", str(tmp_path), *flags], env)
    assert r.returncode == 0, r.stderr
    return json.loads((tmp_path / "cy_eval.json").read_text())["strict_worlds"]


def test_strict_worlds_default_off_and_flips_three_ways(tmp_path):
    assert _strict(tmp_path / "a") is False
    assert _strict(tmp_path / "b", "--strict-worlds") is True
    assert _strict(tmp_path / "c", env={"CY_STRICT_WORLDS": "1"}) is True
    assert _strict(tmp_path / "d", "--no-strict-worlds", env={"CY_STRICT_WORLDS": "1"}) is False  # explicit flag beats env


def test_strict_worlds_constant_default_is_false():
    from cy import common
    assert common.STRICT_WORLDS_DEFAULT is False
