"""Modal (H100), round 2 after the reviews: four containers, base and trained, each serving one model.

- items:  eval seeds 0-2 and fresh seeds 0-2 with the fixed parser; Nemotron's shipped top_p 0.95 (seed 0);
          base only: a "be random" system prompt and temperature 1.3 (seed 0).
- checks: reasoning off: GSM8K full test (1,319), MMLU-Pro 1,000 paired items, tool-use smoke test;
          reasoning on:  GSM8K 300, MMLU-Pro 300, IFEval 541.

    uvx --with numpy modal run fair_dice/stage/modal_round2.py
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

FD = Path(__file__).resolve().parents[1]
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODELS = {"base": ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"),
          "main": ("iNinjaOP/nemotron-3-nano-4b-fair-dice", None)}
PY = "/opt/fd-env/bin/python"
URL = "http://127.0.0.1:8000/v1"
ON = '{"enable_thinking": true}'

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' uv",
                  "uv venv /opt/fd-env --python 3.12",
                  f"uv pip install --python {PY} 'lm_eval[ifeval]==0.4.11' numpy pyarrow",
                  f"{PY} -c \"import nltk; nltk.download('punkt_tab')\"")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(str(FD), "/fd", ignore=["**/__pycache__/**", "**/stage/*.jsonl", "**/results/**", "**/notebooks/**"])
)
app = modal.App("fd-round2", image=image)
cache = modal.Volume.from_name("fd-hf-cache", create_if_missing=True, version=2)


def serve(model, rev):
    cmd = ["vllm", "serve", model, "--served-model-name", "fd", "--port", "8000", "--dtype", "bfloat16",
           "--max-model-len", "16384", "--generation-config", "vllm", "--mamba-ssm-cache-dtype", "float32",
           "--gpu-memory-utilization", "0.90"] + (["--revision", rev] if rev else [])
    p = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            print(open("/tmp/vllm.log").read()[-4000:])
            raise RuntimeError("vLLM exited")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            print(f"served {model} in {time.time() - t0:.0f}s", flush=True)
            return p
        except Exception:
            time.sleep(5)


def tasks(label, group):
    ev = [PY, "-m", "fd.eval", "--base-url", URL, "--model", "fd", "--suite", "items"]
    t = []
    if group == "items":
        for s in (0, 1, 2):
            t.append((f"eval_{s}", ev + ["--seed", str(s)]))
            t.append((f"fresh_{s}", ev + ["--seed", str(s), "--splits", "fresh"]))
        t.append(("shipped_topp095_0", ev + ["--seed", "0", "--top-p", "0.95"]))
        if label == "base":
            t.append(("sysprompt_0", ev + ["--seed", "0", "--system-prompt-file", "/fd/prompts/be_random.txt"]))
            t.append(("temp13_0", ev + ["--seed", "0", "--temperature", "1.3"]))
    else:
        rg = [PY, "-m", "fd.eval", "--base-url", URL, "--model", "fd", "--suite", "regress", "--seed", "0",
              "--data-dir", "/tmp/public"]
        t.append(("regress_off", rg + ["--gsm8k-n", "1319", "--mmlu-n", "1000"]))
        t.append(("tools", [PY, "-m", "fd.eval.tools", "--base-url", URL, "--model", "fd"]))
        t.append(("regress_on", rg + ["--proxy-n", "300", "--proxy-max-tokens", "8192", "--chat-template-kwargs", ON]))
        t.append(("ifeval_on", [PY, "-m", "fd.eval.ifeval", "--base-url", URL, "--model", "fd", "--data-dir", "/tmp/public",
                                "--max-tokens", "8192", "--chat-template-kwargs", ON]))
    return t


@app.function(gpu="H100", timeout=3 * 3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")])
def run_group(label: str, group: str) -> dict:
    model, rev = MODELS[label]
    env = {**os.environ, "PYTHONPATH": "/fd"}
    if group == "checks":
        subprocess.run([PY, "-m", "fd.eval.fetch", "--dest", "/tmp/public"], check=True, cwd="/fd", env=env)
    p = serve(model, rev)
    out = {}
    try:
        cache.commit()
        for name, cmd in tasks(label, group):
            t0 = time.time()
            r = subprocess.run(cmd + ["--out", f"/tmp/{name}.json"], cwd="/fd", env=env, capture_output=True, text=True)
            print(f"{label} {name}: exit {r.returncode} in {time.time() - t0:.0f}s", flush=True)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-3000:], flush=True)
                continue
            out[name] = json.load(open(f"/tmp/{name}.json", encoding="utf-8"))
    finally:
        p.terminate()
    return out


@app.local_entrypoint()
def main():
    dest = FD / "results" / "round2"
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [(m, g) for m in ("base", "main") for g in ("items", "checks")]
    for (m, g), res in zip(jobs, run_group.starmap(jobs, return_exceptions=True)):
        if isinstance(res, Exception):
            print(m, g, "FAILED", repr(res)[:500])
            continue
        for k, v in res.items():
            (dest / f"{m}_{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
        print(m, g, "saved", sorted(res))
