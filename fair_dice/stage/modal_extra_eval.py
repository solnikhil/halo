"""Modal (H100): IFEval and the hackathon-idea test for the base and the trained model, in Halo's vLLM image.

    uvx --with numpy modal run fair_dice/stage/modal_extra_eval.py --models base,main --idea-seeds 0,1,2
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

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python",  # Modal looks for `python` (as in the first entry)
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' uv",
                  "uv venv /opt/fd-env --python 3.12",
                  f"uv pip install --python {PY} 'lm_eval[ifeval]==0.4.11' numpy pyarrow",
                  f"{PY} -c \"import nltk; nltk.download('punkt_tab')\"")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(str(FD), "/fd", ignore=["**/__pycache__/**", "**/stage/*.jsonl", "**/results/**", "**/notebooks/**"])
)
app = modal.App("fd-extra-eval", image=image)
cache = modal.Volume.from_name("fd-hf-cache", create_if_missing=True, version=2)


def serve(model, rev, log):
    cmd = ["vllm", "serve", model, "--served-model-name", "fd", "--port", "8000", "--dtype", "bfloat16",
           "--max-model-len", "4096", "--generation-config", "vllm", "--mamba-ssm-cache-dtype", "float32",
           "--gpu-memory-utilization", "0.90"] + (["--revision", rev] if rev else [])
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            print(open(log).read()[-4000:])
            raise RuntimeError("vLLM exited")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            print(f"served {model} in {time.time() - t0:.0f}s", flush=True)
            return p
        except Exception:
            time.sleep(5)


def run(args):
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd="/fd", env={**os.environ, "PYTHONPATH": "/fd"})


@app.function(gpu="H100", timeout=2 * 3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")])
def extra(label: str, idea_seeds: list[int], ifeval: bool) -> dict:
    model, rev = MODELS[label]
    p = serve(model, rev, "/tmp/vllm.log")
    out = {}
    try:
        cache.commit()
        url = "http://127.0.0.1:8000/v1"
        for s in idea_seeds:
            run([PY, "-m", "fd.eval.ideas", "--base-url", url, "--model", "fd", "--n", "100", "--seed", str(s),
                 "--out", f"/tmp/ideas_{s}.json"])
            out[f"ideas_{s}"] = json.load(open(f"/tmp/ideas_{s}.json", encoding="utf-8"))
        if ifeval:
            run([PY, "-m", "fd.eval.ifeval", "--base-url", url, "--model", "fd", "--data-dir", "/tmp/public",
                 "--out", "/tmp/ifeval.json"])
            out["ifeval"] = json.load(open("/tmp/ifeval.json"))
    finally:
        p.terminate()
    return out


@app.local_entrypoint()
def main(models: str = "base,main", idea_seeds: str = "0,1,2", ifeval: bool = True):
    seeds = [int(s) for s in idea_seeds.split(",")]
    labels = models.split(",")
    dest = FD / "results" / "extra"
    dest.mkdir(parents=True, exist_ok=True)
    for label, res in zip(labels, extra.map(labels, [seeds] * len(labels), [ifeval] * len(labels))):
        for k, v in res.items():
            (dest / f"{label}_{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
        print(label, "saved", sorted(res))
