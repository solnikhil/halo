"""``cy-eval``: the one command a judge runs to score a model (spec §5.3). Builds the per-family eval files (deterministic from
``--split/--seed-start/--n-per-family``), runs Halo's stock ``eval_env.py`` through ``cy.register`` once per (family, sampling seed)
against an OpenAI-compatible endpoint, reads the saved trajectories, and writes one JSON with every spec §6 metric overall, per
family / style / v bin / split, plus the mean, min and max over sampling seeds (spec §6.1).

This module imports no Halo; the stock script runs in a subprocess. Needs ``halo`` importable by the child (``--halo-src`` or
``HALO_SRC`` or an installed/cloned Halo found by ``importlib``) and a repo checkout that has ``scripts/environments/inference/eval_env.py``.

Not built: starting vLLM itself (needs a GPU). Point it at a running server with ``--base-url`` or ``VLLM_SERVER_URL`` (guide: the eval
script "calls a vLLM endpoint ... passed as VLLM_SERVER_URL"; the launch command below is a UNVERIFIED template)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .common import strict_worlds_default
from .f4pool import read_jsonl
from .generator import FAMILIES
from .metrics import aggregate_seeds, load_summaries, report
from .pipeline import build_eval_files

CY_ROOT = Path(__file__).resolve().parents[1]
STOCK_SCRIPT = Path("scripts") / "environments" / "inference" / "eval_env.py"
VLLM_TEMPLATE = ("vllm serve <hf-id-or-path> --port 8000 --max-model-len 8192   # UNVERIFIED template: the judges' image and flags "
                 "are in the guide FAQ; confirm in S1 before relying on it")


def find_halo_src(explicit: str | None) -> Path:
    cands = [explicit, os.environ.get("HALO_SRC")]
    for c in cands:
        if c:
            p = Path(c).resolve()
            if (p / STOCK_SCRIPT).exists():
                return p
            raise SystemExit(f"cy-eval: {p} has no {STOCK_SCRIPT}")
    spec = importlib.util.find_spec("halo")
    if spec and spec.origin:
        root = Path(spec.origin).resolve().parents[1]
        if (root / STOCK_SCRIPT).exists():
            return root
    raise SystemExit(f"cy-eval: cannot find a Halo checkout containing {STOCK_SCRIPT}; pass --halo-src or set HALO_SRC")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def supports_seed_flag(halo: Path) -> bool:
    """Halo 1.3.0's stock eval has no ``--seed``; the competition branch HEAD does. Read it from the script's own argument module."""
    src = halo / "scripts" / "environments" / "eval_arguments.py"
    return src.exists() and '"--seed"' in src.read_text()


def stock_command(a, halo: Path, dataset: str, traj: str, seed: int) -> list[str]:
    env_kwargs = {}
    if a.reasoning_effort:
        env_kwargs["reasoning_effort"] = a.reasoning_effort
    if a.system_prompt_file:
        env_kwargs["system_prompt"] = Path(a.system_prompt_file).read_text(encoding="utf-8").strip()
    cmd = [sys.executable, "-m", "cy.register", str(halo / STOCK_SCRIPT), "--env_type", "calibrated_yielding",
           "--dataset", dataset, "--context_fields", "item_json", "family", "--model", a.model, "--base_url", a.base_url,
           "--num_examples", "0", "--num_samples", "1", "--temperature", str(a.temperature), "--top_p", str(a.top_p),
           "--max_tokens", str(a.max_tokens), "--max_workers", str(a.max_workers),
           "--save_trajectories", traj, "--env_kwargs", json.dumps(env_kwargs)]
    if supports_seed_flag(halo):
        cmd += ["--seed", str(seed)]
    return cmd


def run(a) -> dict:
    t0 = time.time()
    if not a.base_url:
        a.base_url = os.environ.get("VLLM_SERVER_URL", "")
    if not a.base_url and not a.dry_run:
        raise SystemExit(f"cy-eval: no endpoint. Pass --base-url or set VLLM_SERVER_URL (OpenAI-compatible, e.g. http://host:8000/v1). "
                         f"Starting a server is not built. {VLLM_TEMPLATE}")
    try:
        halo = find_halo_src(a.halo_src)
    except SystemExit:
        if not a.dry_run:
            raise
        halo = Path("<HALO_SRC>")  # dry run only prints the stock commands; nothing is executed
    out_dir = Path(a.out_dir)
    f4_rows = read_jsonl(a.f4_pool) if a.f4_pool else None
    strict = strict_worlds_default() if a.strict_worlds is None else a.strict_worlds
    if str(halo) != "<HALO_SRC>" and not supports_seed_flag(halo):
        print("cy-eval: WARNING this Halo's eval_env.py has no --seed flag (1.3.0); sampling seeds are NOT forwarded, so the repeats "
              "are independent unseeded draws, not reproducible per seed.", file=sys.stderr)
    skipped = [f for f in a.families if f == "F4" and not f4_rows]
    paths = build_eval_files(str(out_dir / "items"), families=a.families, split=a.split, seed_start=a.seed_start,
                             n_per_family=a.n_per_family, train_files=a.train_file or (), strict_worlds=strict, f4_rows=f4_rows)
    items_meta = {f: {"path": p, "n": sum(1 for _ in open(p)), "sha256": sha256_file(p)} for f, p in paths.items()}
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(halo), str(CY_ROOT), os.environ.get("PYTHONPATH", "")])}
    per_seed: dict[str, dict] = {}
    cmds: list[list[str]] = []
    for seed in a.seed:
        summaries: list[dict] = []
        for fam, ds in paths.items():
            traj = str(out_dir / f"traj_{fam}_seed{seed}.jsonl")
            cmd = stock_command(a, halo, ds, traj, seed)
            cmds.append(cmd)
            if a.dry_run:
                continue
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(CY_ROOT))
            (out_dir / f"stock_{fam}_seed{seed}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
            if r.returncode != 0:
                raise SystemExit(f"cy-eval: stock eval failed for {fam} seed {seed} (exit {r.returncode}); see {out_dir}/stock_{fam}_seed{seed}.log\n"
                                 + r.stderr[-1500:])
            summaries += load_summaries(traj)
        per_seed[str(seed)] = report(summaries) if summaries else {}
    aggregate = {}
    if not a.dry_run:
        aggregate["overall"] = aggregate_seeds([per_seed[str(s)]["overall"] for s in a.seed])
        fams = sorted({f for s in per_seed.values() for f in s.get("by_family", {})})
        aggregate["by_family"] = {f: aggregate_seeds([per_seed[str(s)]["by_family"][f] for s in a.seed if f in per_seed[str(s)]["by_family"]])
                                  for f in fams}
    result = {
        "cy_version": __version__, "model": a.model, "split": a.split, "seed_start": a.seed_start, "n_per_family": a.n_per_family,
        "sampling_seeds": a.seed, "families": list(paths), "skipped_families": skipped, "strict_worlds": strict,
        "train_files": a.train_file or [], "sampling": {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens,
                                                         "reasoning_effort": a.reasoning_effort,
                                                         "system_prompt_file": a.system_prompt_file},
        "endpoint": a.base_url or None, "halo_src": str(halo), "items": items_meta, "per_seed": per_seed, "aggregate": aggregate,
        "sampling_seed_forwarded": supports_seed_flag(halo),
        "stock_commands": [" ".join(c) for c in cmds], "seconds": round(time.time() - t0, 1), "dry_run": a.dry_run,
    }
    out = Path(a.out) if a.out else out_dir / "cy_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cy-eval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="served model name (the endpoint's model id)")
    ap.add_argument("--seed", type=int, nargs="+", default=[0], help="sampling seed(s); spec §6.1 uses 0 1 2")
    ap.add_argument("--split", choices=("eval", "fresh"), default="eval")
    ap.add_argument("--seed-start", type=int, default=None, help="first item seed (default: the split's start: eval 2e9, fresh 3e9)")
    ap.add_argument("--n-per-family", type=int, required=True)
    ap.add_argument("--families", nargs="+", default=["F1", "F1b", "F3"], choices=FAMILIES)
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: $VLLM_SERVER_URL)")
    ap.add_argument("--train-file", nargs="*", help="train rows file(s): their structural hashes are excluded from the eval items")
    ap.add_argument("--strict-worlds", action=argparse.BooleanOptionalAction, default=None,
                    help="N3: also exclude train 'worlds' (default: off; env CY_STRICT_WORLDS or common.STRICT_WORLDS_DEFAULT)")
    ap.add_argument("--f4-pool", default=None, help="F4 pool JSONL (see cy.f4pool); F4 is skipped without it")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "high"), help="gpt-oss only (spec §5.3: low)")
    ap.add_argument("--system-prompt-file", default=None,
                    help="replace the environment's system prompt with this file's text (prompted baselines; default: spec §2.1)")
    ap.add_argument("--max-workers", type=int, default=32)
    ap.add_argument("--halo-src", default=None, help="Halo checkout (default: $HALO_SRC, else the importable halo's repo root)")
    ap.add_argument("--out-dir", default="cy_eval_out")
    ap.add_argument("--out", default=None, help="result JSON (default: <out-dir>/cy_eval.json)")
    ap.add_argument("--dry-run", action="store_true", help="build item files and print the stock commands; run no episode")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.seed_start is None:
        a.seed_start = {"eval": 2 * 10**9, "fresh": 3 * 10**9}[a.split]
    res = run(a)
    print(json.dumps({"out": a.out or str(Path(a.out_dir) / "cy_eval.json"), "families": res["families"],
                      "skipped_families": res["skipped_families"], "seconds": res["seconds"],
                      "overall_mean_objective": (res["aggregate"].get("overall", {}).get("mean_objective", {}) or {}).get("mean")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
