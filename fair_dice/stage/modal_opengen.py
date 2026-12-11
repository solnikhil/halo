"""Modal (H100): open-ended training targets from the base model, then a quality judge over every target.

    uvx --with numpy modal run fair_dice/stage/modal_opengen.py [--nshards 3]

Step 1 serves the base Nemotron and builds up to 16 distinct normal-style answers per train prompt
(fd/data/opengen.py). Step 2 serves Qwen/Qwen3-14B (reasoning off) and scores each answer 1-10 with NoveltyBench's
rubric (fd/eval/judge.py). Writes fair_dice/stage/open_targets_scored.jsonl.
"""
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

FD = Path(__file__).resolve().parents[1]
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
BASE = ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        ("--mamba-ssm-cache-dtype", "float32"))
FILTER_JUDGE = ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18", ())

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(str(FD), "/fd", ignore=["**/__pycache__/**", "**/notebooks/**", "**/results/**",
                                            "**/stage/train_*.jsonl", "**/stage/eval_*.jsonl", "**/stage/fresh_*.jsonl",
                                            "**/stage/tool_rows.jsonl", "**/stage/open_pools.jsonl",
                                            "**/stage/open_targets_*.jsonl"])
)
app = modal.App("fd-opengen", image=image)
cache = modal.Volume.from_name("fd-hf-cache", create_if_missing=True, version=2)

BUILD = r'''
import json, os, sys, threading, time
sys.path.insert(0, "/fd")
from fd.eval.client import Client
from fd.data import opengen
from fd.eval import diversity
SHARD, NSH = int(os.environ["FD_SHARD"]), int(os.environ["FD_NSHARDS"])
items = [json.loads(l) for l in open("/fd/stage/open_train.jsonl", encoding="utf-8")][SHARD::NSH]
lock = threading.Lock()
def emb(texts):
    with lock:
        return diversity.embed(texts, diversity.SELECT_EMBED)
emb(["warm up"])
c = Client("http://127.0.0.1:8000/v1", "fd", chat_template_kwargs={"enable_thinking": False})
t0 = time.time()
out = opengen.build(c, items, seed=0, embed_fn=emb)
opengen.dump("/tmp/open_targets_avoid.jsonl", out)
n = [len(o["targets"]) for o in out]
print(f"built {len(out)} prompts in {time.time()-t0:.0f}s, mean targets {sum(n)/len(n):.2f}, rows {sum(n)}", flush=True)
'''

SCORE = r'''
import json, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/fd")
from fd.eval.client import GREEDY, Client
from fd.eval.judge import SCORE_SYSTEM, parse_score
recs = [json.loads(l) for l in open("/tmp/open_targets_avoid.jsonl", encoding="utf-8")]
c = Client("http://127.0.0.1:8000/v1", "fd", chat_template_kwargs={"enable_thinking": False}, system_prompt=SCORE_SYSTEM,
           sampling=GREEDY)
jobs = [(i, t) for i, r in enumerate(recs) for t in r["targets"]]
def one(job):
    i, t = job
    u = f"<prompt>\n{recs[i]['prompt']}\n</prompt>\n\n<response>\n{t}\n</response>\n\nReply with only the integer score."
    return parse_score(c.complete(u, n=1, seed=None, max_tokens=16, greedy=True)[0])
with ThreadPoolExecutor(256) as ex:
    scores = list(ex.map(one, jobs))
k = 0
for r in recs:
    r["scores"] = scores[k:k + len(r["targets"])]
    k += len(r["targets"])
with open("/tmp/open_targets_scored.jsonl", "w", encoding="utf-8") as fh:
    for r in recs:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
ok = [s for s in scores if s is not None]
print("scored", len(scores), "unparsed", len(scores) - len(ok), "mean", sum(ok) / max(len(ok), 1), flush=True)
'''


def serve(model, rev, extra):
    cmd = ["vllm", "serve", model, "--served-model-name", "fd", "--port", "8000", "--dtype", "bfloat16",
           "--max-model-len", "8192", "--generation-config", "vllm", "--gpu-memory-utilization", "0.70",
           "--revision", rev, *extra]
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


def stop(p):
    p.terminate()
    try:
        p.wait(120)
    except Exception:
        p.kill()
    time.sleep(10)


@app.function(gpu="H100", timeout=4 * 3600, volumes={"/cache": cache}, secrets=[modal.Secret.from_name("huggingface")])
def build(shard: int, nshards: int) -> str:
    env = {**os.environ, "PYTHONPATH": "/fd", "FD_SHARD": str(shard), "FD_NSHARDS": str(nshards)}
    for script, server in ((BUILD, BASE), (SCORE, FILTER_JUDGE)):
        p = serve(*server)
        try:
            cache.commit()
            open("/tmp/job.py", "w").write(script)
            r = subprocess.run(["python3", "/tmp/job.py"], cwd="/fd", env=env)
            print("job exit", r.returncode, flush=True)
            if r.returncode:
                raise RuntimeError(f"job exited {r.returncode}")
        finally:
            stop(p)
    cache.commit()
    return open("/tmp/open_targets_scored.jsonl", encoding="utf-8").read()


@app.local_entrypoint()
def main(nshards: int = 3, only: str = "", out: str = "open_targets_scored.jsonl"):
    parts = []
    shards = [int(x) for x in only.split(",")] if only else list(range(nshards))
    for res in build.starmap([(i, nshards) for i in shards], return_exceptions=True):
        if isinstance(res, Exception):
            print("shard FAILED", repr(res)[:400])
            continue
        parts.append(res)
    dest = FD / "stage" / out
    dest.write_text("".join(parts), encoding="utf-8")
    print("wrote", dest, "from", len(parts), "shards")
