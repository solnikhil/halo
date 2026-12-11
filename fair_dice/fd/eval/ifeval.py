"""IFEval (Zhou et al. 2023, google/IFEval, 541 prompts) against a served model, graded with the instruction checkers
vendored in lm-evaluation-harness (``lm_eval.tasks.ifeval.utils``, Apache-2.0). Greedy, reasoning off.

    pip install "lm_eval[ifeval]"
    python -m fd.eval.ifeval --base-url URL --model NAME --out ifeval.json
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import Client, strip_think

SRC = ("google/IFEval", "ifeval_input_data.jsonl", "966cd89545d6b6acfd7638bc708b98261ca58e84")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=1280)
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--data-dir", default="data/public")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", help="grade the responses saved in this earlier output file instead of generating")
    a = ap.parse_args(argv)
    try:
        from lm_eval.tasks.ifeval import utils  # imported late so the rest of fd needs no lm_eval
    except ImportError as e:
        utils = None
        print("lm_eval IFEval checkers unavailable, saving responses unscored:", e)

    d = Path(a.data_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "ifeval_input_data.jsonl"
    if not path.exists():
        repo, f, rev = SRC
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}", path)
    docs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if a.score:
        saved = {r["key"]: r["response"] for r in json.load(open(a.score, encoding="utf-8"))["per_prompt"]}
        texts = [saved[doc["key"]] for doc in docs]
    else:
        client = Client(a.base_url, a.model, chat_template_kwargs=json.loads(a.chat_template_kwargs))
        with ThreadPoolExecutor(a.workers) as ex:
            texts = list(ex.map(lambda doc: strip_think(client.complete(
                doc["prompt"], n=1, seed=None, max_tokens=a.max_tokens, greedy=True)[0]), docs))
    if utils is None:
        rows = [{"key": doc["key"], "response": t, "chars": len(t)} for doc, t in zip(docs, texts)]
        Path(a.out).write_text(json.dumps({"n_prompts": len(rows), "unscored": True, "sampling": "greedy",
                                           "max_tokens": a.max_tokens, "per_prompt": rows}, indent=1))
        return 0
    rows = [{"key": doc["key"], **utils.process_results(doc, [t]), "chars": len(t), "response": t}
            for doc, t in zip(docs, texts)]
    inst_s = [x for r in rows for x in r["inst_level_strict_acc"]]
    inst_l = [x for r in rows for x in r["inst_level_loose_acc"]]
    out = {"n_prompts": len(rows),
           "prompt_level_strict_acc": sum(r["prompt_level_strict_acc"] for r in rows) / len(rows),
           "inst_level_strict_acc": sum(inst_s) / len(inst_s),
           "prompt_level_loose_acc": sum(r["prompt_level_loose_acc"] for r in rows) / len(rows),
           "inst_level_loose_acc": sum(inst_l) / len(inst_l),
           "sampling": "greedy", "max_tokens": a.max_tokens, "per_prompt": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_prompt"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
