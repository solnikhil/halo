"""Modal (H100), round 3: the same full eval for every model, three containers per model in parallel.

    uvx --with numpy modal run fair_dice/stage/modal_round3.py --models base,main,v2,v2s7,v2coin,matched [--tag r3]

Per model:
- items:  eval and fresh splits, seeds 0-4, fixed parser; shipped top_p 0.95 (seed 0); base only: "be random" system
          prompt and temperature 1.3 (seeds 0-2)
- checks: reasoning off: GSM8K full test, MMLU-Pro 1,000 paired, IFEval, tool check (60 round-2 items + 120 new);
          reasoning on: GSM8K 300, MMLU-Pro 300, IFEval, tool check (60)
- ideas:  hackathon ideas, seeds 0-2
Results land in fair_dice/results/<tag>/<model>_<task>.json.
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
for _r in ("v2", "v2s7", "v2coin", "matched"):
    MODELS[_r] = (f"iNinjaOP/fd-nemotron-{_r}", None)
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
app = modal.App("fd-round3", image=image)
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
    tl = [PY, "-m", "fd.eval.tools", "--base-url", URL, "--model", "fd"]
    ie = [PY, "-m", "fd.eval.ifeval", "--base-url", URL, "--model", "fd", "--data-dir", "/tmp/public"]
    rg = [PY, "-m", "fd.eval", "--base-url", URL, "--model", "fd", "--suite", "regress", "--seed", "0",
          "--data-dir", "/tmp/public"]
    t = []
    if group == "items":
        for s in range(5):
            t.append((f"eval_{s}", ev + ["--seed", str(s)]))
            t.append((f"fresh_{s}", ev + ["--seed", str(s), "--splits", "fresh"]))
        t.append(("shipped_topp095_0", ev + ["--seed", "0", "--top-p", "0.95"]))
        if label == "base":
            for s in range(3):
                t.append((f"sysprompt_{s}", ev + ["--seed", str(s), "--system-prompt-file", "/fd/prompts/be_random.txt"]))
                t.append((f"temp13_{s}", ev + ["--seed", str(s), "--temperature", "1.3"]))
    elif group == "checks":
        t += [("tools_off", tl), ("tools_off_new", tl + ["--n-per-tool", "20", "--seed", "1"]),
              ("tools_on", tl + ["--chat-template-kwargs", ON, "--max-tokens", "4096"]),
              ("ifeval_off", ie), ("regress_off", rg + ["--gsm8k-n", "1319", "--mmlu-n", "1000"]),
              ("regress_on", rg + ["--proxy-n", "300", "--proxy-max-tokens", "8192", "--chat-template-kwargs", ON]),
              ("ifeval_on", ie + ["--max-tokens", "8192", "--chat-template-kwargs", ON])]
    elif group == "dev":  # model selection uses the dev split only, never the eval split
        t += [(f"dev_{s}", ev + ["--seed", str(s), "--splits", "dev"]) for s in range(3)]
    else:
        t += [(f"ideas_{s}", [PY, "-m", "fd.eval.ideas", "--base-url", URL, "--model", "fd", "--n", "100",
                              "--seed", str(s)]) for s in range(3)]
    return t


@app.function(gpu="H100", timeout=4 * 3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")])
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
def main(models: str = "base,main", tag: str = "r3", groups: str = "items,checks,ideas"):
    dest = FD / "results" / tag
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [(m, g) for m in models.split(",") for g in groups.split(",")]
    for (m, g), res in zip(jobs, run_group.starmap(jobs, return_exceptions=True)):
        if isinstance(res, Exception):
            print(m, g, "FAILED", repr(res)[:500])
            continue
        for k, v in res.items():
            (dest / f"{m}_{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
        print(m, g, "saved", sorted(res))
