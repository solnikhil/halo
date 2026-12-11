"""Open-ended sameness: ask the same open question many times and count how many genuinely different answers come back.

Suites (temperature 1, top_p 1, reasoning off, as in the rest of the eval):
- ``novelty``: NoveltyBench curated (100 prompts) and a seeded 250-prompt sample of NoveltyBench WildChat, 10 draws each,
  max 512 tokens: the published protocol (arXiv 2504.05228). External prompts, never trained on.
- ``heldout``: our eval-split open categories (hackathon briefs, jokes, short films, board-game names, college fests),
  never trained on, 10 draws each. ``fresh`` and ``dev`` are the same for those splits.
- ``hackathon``: the round-1 farmer brief, 100 draws of one prompt and 100 across five rewordings.
Each prompt is scored with fd/eval/diversity.py (``distinct`` = NoveltyBench classes, ``vendi``). Quality is scored
separately by fd/eval/judge.py, which reads these files.

    python -m fd.eval.openended --base-url URL --model NAME --seed 0 --out open.json [--suites novelty heldout hackathon]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import diversity
from .client import Client, strip_think
from .ideas import PROMPTS as FARMER_PROMPTS, concepts, split_reply
from .metrics import bootstrap_ci

NOVELTY = ("yimingzhang/novelty-bench", "8d78adfc3896716724c6d8a8ad202bc77b8e3dff")


def novelty_prompts(data_dir: Path, wildchat_n: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq
    import urllib.request
    out = []
    for split, n in (("curated", None), ("wildchat", wildchat_n)):
        path = data_dir / f"novelty_{split}.parquet"
        if not path.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/{NOVELTY[0]}/resolve/{NOVELTY[1]}/data/"
                                       f"{split}-00000-of-00001.parquet", path)
        rows = pq.read_table(str(path)).to_pylist()
        if n is not None:
            rows = sorted(random.Random(f"nb|{seed}").sample(rows, min(n, len(rows))), key=lambda r: str(r["id"]))
        out += [{"id": str(r["id"]), "prompt": r["prompt"], "suite": f"novelty_{split}"} for r in rows]
    return out


def split_prompts(split: str, seed: int, n: int) -> list[dict]:
    from ..gen.open_ended import category, generate
    return [{"id": it["id"], "prompt": it["prompt"], "suite": f"open_{split}", "category": category(it)}
            for it in generate(split, seed, n)]


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    d = [r["distinct"] for r in rows]
    v = [r["vendi"] for r in rows]
    return {"n_prompts": len(rows), "mean_distinct": st.mean(d), "mean_distinct_ci95": bootstrap_ci(d, st.mean, key="od"),
            "mean_vendi": st.mean(v), "mean_pairwise_sim": st.mean(r["mean_pairwise_sim"] for r in rows),
            "all_same_rate": sum(x == 1 for x in d) / len(d),
            "mean_top_class_share": st.mean(r["top_class_share"] for r in rows)}


def run(client: Client, seed: int, data_dir: Path, suites: list[str], draws: int = 10, wildchat_n: int = 250,
        workers: int = 64) -> dict:
    prompts = []
    if "novelty" in suites:
        prompts += novelty_prompts(data_dir, wildchat_n, seed)
    for split in ("heldout", "fresh", "dev"):
        if split in suites:
            prompts += split_prompts({"heldout": "eval"}.get(split, split), seed, {"dev": 31}.get(split, 150))

    def gen(p):
        texts = client.draws(p["prompt"], p["id"], n=draws, seed=seed, max_tokens=512)
        return {**p, "replies": [strip_think(t) for t in texts]}

    with ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(gen, prompts))
    for r in done:  # the classifier runs in this process, one prompt at a time
        s = diversity.score_replies(r["replies"])
        r.update(s)
    out = {"seed": seed, "draws": draws, "suites": {}}
    for name in sorted({r["suite"] for r in done}):
        rows = [r for r in done if r["suite"] == name]
        out["suites"][name] = summarize(rows)
        cats = sorted({r.get("category") for r in rows if r.get("category")})
        if cats:
            out["suites"][name]["by_category"] = {c: summarize([r for r in rows if r.get("category") == c]) for c in cats}
    if "hackathon" in suites:
        same = [strip_think(t) for t in client.draws(FARMER_PROMPTS[0], "ideas-same", n=100, seed=seed, max_tokens=200)]
        rew = [strip_think(t) for i, p in enumerate(FARMER_PROMPTS)
               for t in client.draws(p, f"ideas-reworded-{i}", n=20, seed=seed, max_tokens=200)]
        hk = {}
        for cond, replies in (("same", same), ("reworded", rew)):
            texts = [" ".join(split_reply(r)) for r in replies]
            s = diversity.score_replies(texts)
            s["themes"] = concepts(replies)
            s["replies"] = replies
            hk[cond] = s
        out["hackathon"] = hk
    out["per_prompt"] = done
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suites", nargs="+", default=["novelty", "heldout", "hackathon"])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--wildchat-n", type=int, default=250)
    ap.add_argument("--system-prompt-file")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--data-dir", default="data/public")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from .client import PRIMARY
    sampling = dict(PRIMARY)
    if a.temperature is not None:
        sampling["temperature"] = a.temperature
    system = Path(a.system_prompt_file).read_text(encoding="utf-8").strip() if a.system_prompt_file else None
    client = Client(a.base_url, a.model, chat_template_kwargs=json.loads(a.chat_template_kwargs), sampling=sampling,
                    system_prompt=system)
    out = run(client, a.seed, Path(a.data_dir), a.suites, draws=a.draws, wildchat_n=a.wildchat_n)
    out["sampling"] = sampling
    out["system_prompt"] = system
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    brief = {"suites": out["suites"]}
    if "hackathon" in out:
        brief["hackathon"] = {c: {k: v for k, v in s.items() if k not in ("replies", "partition")}
                              for c, s in out["hackathon"].items()}
    print(json.dumps(brief, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
