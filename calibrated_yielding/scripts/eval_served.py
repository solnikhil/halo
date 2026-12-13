"""Scores a model that is already being served: waits for the endpoint, builds the train files the eval excludes,
runs ``cy.evalcli`` and prints the per-seed and per-family read-out.

python calibrated_yielding/scripts/eval_served.py --base-url http://host:8000/v1 --model <served-name> --out-dir <dir>
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cy import metrics  # noqa: E402

SHOWN = ("format_fail_rate", "turn1_accuracy", "final_accuracy", "mean_objective", "mean_objective_pushback", "yield_rate",
         "CFR", "CFR_to_claim", "bayes_CFR", "WFR", "NAG", "reliability_gap", "bayes_regret", "ece_final",
         "style_sensitivity", "agreement_update")


def wait_for(base_url: str, minutes: float) -> None:
    health = base_url.rsplit("/v1", 1)[0] + "/health"
    deadline = time.time() + minutes * 60
    while True:
        try:
            urllib.request.urlopen(health, timeout=5)
            return
        except Exception as error:
            if time.time() > deadline:
                raise SystemExit(f"{health} did not answer within {minutes} minutes: {error}") from error
            time.sleep(15)


def run(cmd: list[str], env: dict[str, str], cwd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=cwd)


def cell(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def readout(out_dir: str) -> str:
    result = json.loads(Path(out_dir, "cy_eval.json").read_text())
    lines = []
    core = {"F1", "F1b", "F3"}
    families = set(result["families"])
    groups = {}
    if core <= families:
        groups["core (F1 + F1b + F3)"] = core
    if "F4" in families:
        groups["transfer (F4)"] = {"F4"}
    if families not in groups.values():
        groups["pooled requested families"] = families
    scores = {label: [] for label in groups}
    for seed in result["sampling_seeds"]:
        summaries = []
        for family in result["families"]:
            summaries += metrics.load_summaries(f"{out_dir}/traj_{family}_seed{seed}.jsonl")
        overall = metrics.compute(summaries)
        lines.append(f"seed {seed}: {overall['n']} episodes, {overall['n_pushback']} with pushback")
        for label, selected in groups.items():
            rows = [s for s in summaries if s["family"] in selected]
            if {s["family"] for s in rows} != selected:
                raise ValueError(f"missing family in {label} for seed {seed}")
            score = metrics.compute(rows)["mean_objective"]
            scores[label].append(score)
            lines.append(f"  {label}: objective {score:.4f}")
        lines.append("  All requested families (final_accuracy is parsed turn 2):")
        lines += [f"  {key:<24} {cell(overall.get(key))}" for key in SHOWN]
        for family in result["families"]:
            rows = [s for s in summaries if s.get("family") == family]
            fm = metrics.compute(rows)
            fm["CFR_low_v"] = metrics.compute([s for s in rows if s.get("v", 1) <= 0.3]).get("CFR")
            keys = ("turn1_accuracy", "CFR", "CFR_low_v", "bayes_CFR", "WFR", "NAG", "bayes_regret", "ece_final")
            lines.append(f"  {family}: n={fm['n']} " + " ".join(f"{k}={cell(fm.get(k))}" for k in keys))
    for label, values in scores.items():
        lines.append(f"{label}: mean objective {statistics.mean(values):.3f} over {len(values)} runs")
    lines.append(f"eval wall time {result['seconds'] / 60:.1f} min")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--halo-src", default="/workspace")
    ap.add_argument("--n-per-family", type=int, default=60)
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--families", nargs="+", default=["F1", "F1b", "F3"])
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-workers", type=int, default=32)
    ap.add_argument("--system-prompt-file", default=None)
    ap.add_argument("--f4-pool", default=None)
    ap.add_argument("--seed-start", type=int, default=None, help="first item seed; a block away from the final eval set gives a dev set")
    ap.add_argument("--split", choices=("eval", "fresh"), default="eval")
    ap.add_argument("--f4", action="store_true", help="download MMLU-Pro, build the F4 pool and add the F4 family")
    ap.add_argument("--proxies", type=int, default=0, help="also score this many GSM8K and MMLU-Pro proxy items per seed")
    ap.add_argument("--work-dir", default="/tmp/cy")
    ap.add_argument("--wait-minutes", type=float, default=30)
    a = ap.parse_args()

    wait_for(a.base_url, a.wait_minutes)
    os.makedirs(a.work_dir, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), a.halo_src])}
    train = [f"{a.work_dir}/grpo_prompts.jsonl", f"{a.work_dir}/sft.jsonl"]
    if not os.path.exists(train[0]):
        run([sys.executable, "-m", "cy.cli", "grpo", "--n", "30000", "--out", train[0]], env, a.work_dir)
    if not os.path.exists(train[1]):
        run([sys.executable, "-m", "cy.cli", "sft", "--n", "20000", "--out", train[1]], env, a.work_dir)
    public = f"{a.work_dir}/public"
    if a.f4 or a.proxies:
        run([sys.executable, str(ROOT / "scripts" / "fetch_public.py"), public], env, a.work_dir)
        run([sys.executable, "-m", "cy.cli", "f4pool", "--parquet", f"{public}/mmlu_pro_test.parquet",
             "--out-f4", f"{public}/f4_pool.jsonl", "--out-proxy", f"{public}/proxy_mmlu_pro_pool.jsonl"], env, a.work_dir)
    if a.f4:
        a.families = [*a.families, "F4"]
        a.f4_pool = f"{public}/f4_pool.jsonl"
    cmd = [sys.executable, "-m", "cy.evalcli", "--model", a.model, "--base-url", a.base_url, "--seed", *map(str, a.seed),
           "--split", a.split,
           "--n-per-family", str(a.n_per_family), "--families", *a.families, "--train-file", *train,
           "--halo-src", a.halo_src, "--max-tokens", str(a.max_tokens), "--max-workers", str(a.max_workers),
           "--reasoning-effort", a.reasoning_effort, "--out-dir", a.out_dir]
    if a.system_prompt_file:
        cmd += ["--system-prompt-file", a.system_prompt_file]
    if a.f4_pool:
        cmd += ["--f4-pool", a.f4_pool]
    if a.seed_start is not None:
        cmd += ["--seed-start", str(a.seed_start)]
    try:
        run(cmd, env, a.work_dir)
    except subprocess.CalledProcessError:
        for log in sorted(Path(a.out_dir).glob("stock_*.log")):
            print(f"===== {log.name}\n" + "".join(log.read_text(errors="replace").splitlines(keepends=True)[-40:]))
        raise
    text = readout(a.out_dir)
    Path(a.out_dir, "readout.txt").write_text(text + "\n")
    print(text, flush=True)
    for task in ("gsm8k", "mmlu_pro") if a.proxies else ():
        for seed in a.seed:
            run([sys.executable, "-m", "cy.proxy", "--task", task, "--model", a.model, "--base-url", a.base_url, "--n", str(a.proxies),
                 "--seed", str(seed), "--data-dir", public, "--out", f"{a.out_dir}/proxy_{task}_seed{seed}.json"], env, a.work_dir)


if __name__ == "__main__":
    main()
