"""Modal (H100), round 4: open-ended sameness for every model, Fair Dice items and checks for the new ones, and an LLM
judge for quality.

    uvx --with numpy modal run fair_dice/stage/modal_round4.py --models base,v2coin,v3,v3s,v3h --groups open
    uvx --with numpy modal run fair_dice/stage/modal_round4.py --models v3,v3s,v3h --groups items,checks
    uvx --with numpy modal run fair_dice/stage/modal_round4.py --judge
Results land in fair_dice/results/r4/<model>_<task>.json (judged copies end in _judged.json).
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
MODELS = {"base": ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f")}
for _r in ("v2coin", "v3", "v3h", "v3q", "v3s7"):
    MODELS[_r] = (f"iNinjaOP/fd-nemotron-{_r}", None)
JUDGE = ("Qwen/Qwen3-32B-FP8", "aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df")
PY = "/opt/fd-env/bin/python"
URL = "http://127.0.0.1:8000/v1"
ON = '{"enable_thinking": true}'

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' uv",
                  "uv venv /opt/fd-env --python 3.12",
                  f"uv pip install --python {PY} 'lm_eval[ifeval]==0.4.11' numpy pyarrow sentencepiece protobuf tiktoken",
                  f"{PY} -c \"import nltk; nltk.download('punkt_tab')\"",
                  "python3 -m pip install --no-cache-dir pyarrow sentencepiece protobuf")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(str(FD), "/fd", ignore=["**/__pycache__/**", "**/stage/*.jsonl", "**/results/**", "**/notebooks/**"])
)
app = modal.App("fd-round4", image=image)
cache = modal.Volume.from_name("fd-hf-cache", create_if_missing=True, version=2)


def serve(model, rev, extra=()):
    cmd = ["vllm", "serve", model, "--served-model-name", "fd", "--port", "8000", "--dtype", "bfloat16",
           "--max-model-len", "16384", "--generation-config", "vllm", "--gpu-memory-utilization", "0.85",
           *extra] + (["--revision", rev] if rev else [])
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
    op = ["python3", "-m", "fd.eval.openended", "--base-url", URL, "--model", "fd", "--data-dir", "/tmp/public"]
    ev = [PY, "-m", "fd.eval", "--base-url", URL, "--model", "fd", "--suite", "items"]
    tl = [PY, "-m", "fd.eval.tools", "--base-url", URL, "--model", "fd"]
    ie = [PY, "-m", "fd.eval.ifeval", "--base-url", URL, "--model", "fd", "--data-dir", "/tmp/public"]
    rg = [PY, "-m", "fd.eval", "--base-url", URL, "--model", "fd", "--suite", "regress", "--seed", "0",
          "--data-dir", "/tmp/public"]
    t = []
    if group == "open":
        t += [(f"open_dev_{s}", op + ["--seed", str(s), "--suites", "dev"]) for s in range(3)]
        t += [(f"open_{s}", op + ["--seed", str(s), "--suites", "novelty", "heldout", "hackathon"]) for s in range(3)]
        t += [("open_fresh_0", op + ["--seed", "0", "--suites", "fresh"])]
        if label == "base":
            t += [("open_sysdiverse_0", op + ["--seed", "0", "--suites", "novelty", "heldout", "hackathon",
                                              "--system-prompt-file", "/fd/prompts/be_diverse.txt"]),
                  ("open_temp13_0", op + ["--seed", "0", "--suites", "novelty", "heldout", "hackathon",
                                          "--temperature", "1.3"])]
    elif group == "items":
        for s in range(5):
            t.append((f"eval_{s}", ev + ["--seed", str(s)]))
            t.append((f"fresh_{s}", ev + ["--seed", str(s), "--splits", "fresh"]))
        t += [(f"dev_{s}", ev + ["--seed", str(s), "--splits", "dev"]) for s in range(3)]
        t.append(("shipped_topp095_0", ev + ["--seed", "0", "--top-p", "0.95"]))
    elif group == "checks":
        t += [("tools_off", tl), ("tools_off_new", tl + ["--n-per-tool", "20", "--seed", "1"]),
              ("tools_on", tl + ["--chat-template-kwargs", ON, "--max-tokens", "4096"]),
              ("ifeval_off", ie), ("regress_off", rg + ["--gsm8k-n", "1319", "--mmlu-n", "1000"]),
              ("regress_on", rg + ["--proxy-n", "300", "--proxy-max-tokens", "8192", "--chat-template-kwargs", ON]),
              ("ifeval_on", ie + ["--max-tokens", "8192", "--chat-template-kwargs", ON])]
    return t


@app.function(gpu="H100", timeout=5 * 3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")])
def run_group(label: str, group: str) -> dict:
    model, rev = MODELS[label]
    env = {**os.environ, "PYTHONPATH": "/fd"}
    subprocess.run([PY, "-m", "fd.eval.fetch", "--dest", "/tmp/public"], check=True, cwd="/fd", env=env)
    chk = subprocess.run(["python3", "-c", "import sys, torch, pyarrow; print(sys.executable, torch.__version__)"],
                         capture_output=True, text=True)
    print("python3 check:", chk.stdout.strip(), chk.stderr.strip()[-300:], flush=True)
    p = serve(model, rev, ("--mamba-ssm-cache-dtype", "float32"))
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
            out[name] = open(f"/tmp/{name}.json", encoding="utf-8").read()
    finally:
        p.terminate()
    cache.commit()
    return out


@app.function(gpu="H100", timeout=4 * 3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")])
def judge(files: dict) -> dict:
    env = {**os.environ, "PYTHONPATH": "/fd"}
    os.makedirs("/tmp/j", exist_ok=True)
    for name, text in files.items():
        open(f"/tmp/j/{name}", "w", encoding="utf-8").write(text)
    p = serve(*JUDGE, ("--max-num-seqs", "256"))
    try:
        cache.commit()
        r = subprocess.run(["python3", "-m", "fd.eval.judge", "--base-url", URL, "--model", "fd", "--inputs",
                            *[f"/tmp/j/{n}" for n in files]], cwd="/fd", env=env, capture_output=True, text=True)
        print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
    finally:
        p.terminate()
    return {n.replace(".json", "_judged.json"): open(f"/tmp/j/{n.replace('.json', '_judged.json')}", encoding="utf-8").read()
            for n in files if os.path.exists(f"/tmp/j/{n.replace('.json', '_judged.json')}")}


@app.local_entrypoint()
def main(models: str = "base", groups: str = "open", judge_only: bool = False, judge_glob: str = "*_open_0.json,*_open_sys*_0.json,*_open_temp13_0.json"):
    dest = FD / "results" / "r4"
    dest.mkdir(parents=True, exist_ok=True)
    if judge_only:
        names = sorted({p.name for g in judge_glob.split(",") for p in dest.glob(g) if "_judged" not in p.name})
        res = judge.remote({n: (dest / n).read_text(encoding="utf-8") for n in names})
        for n, text in res.items():
            (dest / n).write_text(text, encoding="utf-8")
        print("judged", sorted(res))
        return
    jobs = [(m, g) for m in models.split(",") for g in groups.split(",")]
    for (m, g), res in zip(jobs, run_group.starmap(jobs, return_exceptions=True)):
        if isinstance(res, Exception):
            print(m, g, "FAILED", repr(res)[:500])
            continue
        for k, v in res.items():
            (dest / f"{m}_{k}.json").write_text(v, encoding="utf-8")
        print(m, g, "saved", sorted(res))
