"""One command that scores a served model on Fair Dice.

    python -m fd.eval --base-url http://localhost:8000/v1 --model NAME --seed 0 --out results.json

- Items: generated in-process from ``--splits`` (default ``eval canonical``) with ``--seed``, so the judges' seed picks fresh
  parameters for every family, or read from ``--items file.jsonl`` (the item schema in fd/schema.py; judges may write their own).
- ``dist`` items: ``--draws`` samples each under the sampling contract (fd/eval/client.py), scored by excess TV.
- ``single`` items: ``--single-draws`` samples at T=1 plus one greedy reply.
- ``open`` items: ``--draws`` samples, scored by top-1 and distinct share.
- ``regress``: GSM8K and MMLU-Pro proxies, greedy, ``--proxy-n`` items each (inputs from ``python -m fd.eval.fetch``).

Start the server with ``--generation-config vllm``. For Nemotron, the default ``--chat-template-kwargs`` turns reasoning off,
matching how the model is trained.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import metrics, openended, proxy
from .client import GREEDY, PRIMARY, Client
from .parse import parse


def load_items(a) -> list[dict]:
    if a.items:
        items = []
        for p in a.items:
            items += [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        return items
    from ..gen.core import generate
    items = []
    for split in a.splits:
        items += generate(split, a.seed, a.n_units)
    return items


def score_item(client: Client, it: dict, a) -> dict:
    if it["kind"] == "single":
        texts = client.draws(it["prompt"], it["id"], n=a.single_draws, seed=a.seed, max_tokens=a.max_tokens)
        greedy = client.complete(it["prompt"], n=1, seed=None, max_tokens=a.max_tokens, greedy=True)[0]
        r = metrics.score_single(it, [parse(t, it) for t in texts], parse(greedy, it))
    else:
        texts = client.draws(it["prompt"], it["id"], n=a.draws, seed=a.seed, max_tokens=a.max_tokens)
        parsed = [parse(t, it) for t in texts]
        r = metrics.score_dist(it, parsed) if it["kind"] == "dist" else metrics.score_open(it, parsed)
    r["split"], r["template_id"], r["twin_id"] = it["split"], it.get("template_id"), it.get("twin_id")
    r["examples"] = [t[:120] for t in texts[:3]]
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fd.eval", description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suite", choices=("all", "items", "regress", "open"), default="all",
                    help="all = items + regress + open (open-ended sameness: NoveltyBench, held-out categories, hackathon)")
    ap.add_argument("--open-suites", nargs="+", default=["novelty", "heldout", "hackathon"])
    ap.add_argument("--splits", nargs="+", default=["eval", "canonical"])
    ap.add_argument("--n-units", type=int, default=150, help="units per generated split (a dist item plus its twin)")
    ap.add_argument("--items", nargs="*", help="score these item files instead of generating")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--single-draws", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=256, help="long enough that a base model's explained answer finishes")
    ap.add_argument("--decoding", choices=("primary", "shipped"), default="primary",
                    help="shipped = send no sampling values, so the server's generation config applies (start vLLM without "
                         "--generation-config vllm for this)")
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--temperature", type=float, help="baseline: override the sampled temperature (primary decoding)")
    ap.add_argument("--top-p", type=float, help="override top_p, e.g. 0.95 = Nemotron's shipped value")
    ap.add_argument("--system-prompt-file", help="baseline: prepend this system prompt to every request")
    ap.add_argument("--proxy-n", type=int, default=300)
    ap.add_argument("--gsm8k-n", type=int, help="GSM8K items (default --proxy-n)")
    ap.add_argument("--mmlu-n", type=int, help="MMLU-Pro items (default --proxy-n)")
    ap.add_argument("--proxy-max-tokens", type=int, default=2048)
    ap.add_argument("--data-dir", default="data/public")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.base_url:
        raise SystemExit("fd.eval: no endpoint. Pass --base-url or set VLLM_SERVER_URL.")
    sampling = dict(PRIMARY) if a.decoding == "primary" else {}
    if a.temperature is not None:
        sampling["temperature"] = a.temperature
    if a.top_p is not None:
        sampling["top_p"] = a.top_p
    system = Path(a.system_prompt_file).read_text(encoding="utf-8").strip() if a.system_prompt_file else None
    client = Client(a.base_url, a.model, chat_template_kwargs=json.loads(a.chat_template_kwargs),
                    sampling=sampling, system_prompt=system)
    t0 = time.time()
    out: dict = {"model": a.model, "seed": a.seed, "suite": a.suite, "decoding": a.decoding,
                 "sampling_contract": {"primary": sampling or "server generation config",
                                       "greedy": GREEDY, "chat_template_kwargs": client.ctk, "draws": a.draws,
                                       "single_draws": a.single_draws, "max_tokens": a.max_tokens,
                                       "system_prompt": system}}
    if a.suite in ("all", "items"):
        items = load_items(a)
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(lambda it: score_item(client, it, a), items))
        out["n_items"] = len(items)
        out["summary"] = {"all": metrics.summarize(rows)}
        for split in sorted({r["split"] for r in rows}):
            out["summary"][split] = metrics.summarize([r for r in rows if r["split"] == split])
        out["per_item"] = rows
    def save():  # after every suite, so a later suite that fails or is stopped keeps the earlier scores
        out["seconds"] = round(time.time() - t0, 1)
        Path(a.out).write_text(json.dumps(out, indent=1))

    def guarded(name, fn):
        """With --suite all, a failing regress or open suite (a missing optional package, no network) is recorded in
        the output and the rest still runs; asked for on its own, the error is raised."""
        if a.suite != "all":
            return fn()
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            out.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"[:500]
            print(f"fd.eval: suite {name} failed and was skipped: {out['errors'][name]}", file=sys.stderr)
            return None

    save()
    if a.suite in ("all", "regress"):
        d = Path(a.data_dir)
        reg = guarded("regress", lambda: {
            "gsm8k": proxy.run("gsm8k", proxy.read_gsm8k(d / "gsm8k_test.parquet"), client, n=a.gsm8k_n or a.proxy_n,
                               seed=a.seed, max_tokens=a.proxy_max_tokens, workers=a.workers),
            "mmlu_pro": proxy.run("mmlu_pro", proxy.read_mmlu_pro(d / "mmlu_pro_test.parquet"), client,
                                  n=a.mmlu_n or a.proxy_n, seed=a.seed, max_tokens=a.proxy_max_tokens, workers=a.workers)})
        if reg is not None:
            out["regress"] = reg
        save()
    if a.suite in ("all", "open"):
        op = guarded("open", lambda: openended.run(client, a.seed, Path(a.data_dir), a.open_suites))
        if op is not None:
            out["open"] = op
    save()
    brief = {k: v for k, v in out.items() if k not in ("per_item", "open")}
    if "open" in out:
        brief["open"] = out["open"]["suites"]
    print(json.dumps(brief, indent=1)[:6000])
    return 1 if out.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
