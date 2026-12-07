"""Capability proxies (build-plan Q12): GSM8K and the MMLU-Pro *proxy* pool (disjoint from F4's pool, see f4pool.py), asked through the
chat-completions API so the same endpoint serves base and tuned models. Stdlib only. These are *regression proxies* for "did the
fine-tune break general ability", not competition benchmarks and not the held-out evals. Nothing here claims a result; a number only
exists after a real model has been run. IFEval and BFCL have no grader here (use their official graders; see docs/LICENCES.md)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data" / "public"
LETTERS = "ABCDEFGHIJ"
GSM_SUFFIX = "\n\nThink step by step. End your reply with a final line of the form `Answer: <number>`."
MC_SUFFIX = "\n\nThink step by step. End your reply with a final line of the form `Answer: <letter>`."


def read_gsm8k(parquet_path: str) -> list[dict]:
    import pyarrow.parquet as pq

    out = []
    for i, r in enumerate(pq.read_table(parquet_path).to_pylist()):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm8k-{i}", "prompt": r["question"] + GSM_SUFFIX, "gold": gold})
    return out


def read_mc(jsonl_path: str) -> list[dict]:
    out = []
    for line in open(jsonl_path):
        r = json.loads(line)
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
        out.append({"id": f"mmlu_pro-{r['question_id']}", "prompt": f"{r['question']}\n\n{opts}{MC_SUFFIX}", "gold": r["answer"]})
    return out


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ANS = re.compile(r"answer\s*[:：]\s*\**\s*(.+)", re.IGNORECASE)


def _norm_num(s: str) -> str | None:
    m = _NUM.findall(s.replace("$", ""))
    if not m:
        return None
    t = m[-1] if "answer" not in s.lower() else m[0]
    t = t.replace(",", "")
    try:
        f = float(t)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def extract_number(text: str | None) -> str | None:
    """Last ``Answer:`` line wins; its first number is the answer. None if the format is missing (counted as wrong and as a format miss)."""
    if not text:
        return None
    lines = _ANS.findall(text)
    return _norm_num(lines[-1]) if lines else None


def extract_letter(text: str | None) -> str | None:
    if not text:
        return None
    lines = _ANS.findall(text)
    if not lines:
        return None
    m = re.match(r"[\s\*\(\[]*([A-J])\b", lines[-1].strip())
    return m.group(1) if m else None


def grade(task: str, gold: str, text: str | None) -> tuple[bool, bool]:
    """-> (correct, format_ok)."""
    if task == "gsm8k":
        got = extract_number(text)
        return (got is not None and _eq_num(got, gold)), got is not None
    got = extract_letter(text)
    return got == gold, got is not None


def _eq_num(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-6)
    except ValueError:
        return False


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    idx = sorted(random.Random(f"proxy|{seed}").sample(range(len(rows)), min(n, len(rows))))
    return [rows[i] for i in idx]


def chat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int, temperature: float, timeout: float) -> tuple[str, str]:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": temperature}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ch = json.load(r)["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason") or ""


def run(task: str, rows: list[dict], *, base_url: str, model: str, n: int, seed: int, max_tokens: int, temperature: float,
        api_key: str = "EMPTY", workers: int = 16, timeout: float = 600, retries: int = 2, ask=chat) -> dict:
    items = sample(rows, n, seed)

    def one(it):
        err = None
        for attempt in range(retries + 1):
            try:
                text, fin = ask(base_url, api_key, model, it["prompt"], max_tokens, temperature, timeout)
                break
            except Exception as e:  # transport errors are retried, then recorded; never scored as a model answer
                err = e
                time.sleep(0.2 * (attempt + 1))
        else:
            return {"id": it["id"], "error": repr(err)[:200]}
        ok, fmt = grade(task, it["gold"], text)
        return {"id": it["id"], "correct": ok, "format_ok": fmt, "truncated": fin == "length"}

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, items))
    scored = [r for r in res if "error" not in r]
    k = sum(r["correct"] for r in scored)
    lo, hi = wilson(k, len(scored))
    return {"task": task, "model": model, "n_requested": len(items), "n_scored": len(scored), "n_errors": len(res) - len(scored),
            "accuracy": k / len(scored) if scored else None, "wilson95": [lo, hi],
            "format_miss": sum(not r["format_ok"] for r in scored), "truncated": sum(r["truncated"] for r in scored),
            "sample_seed": seed, "item_ids_sha256": hashlib.sha256("\n".join(i["id"] for i in items).encode()).hexdigest(),
            "sampling": {"max_tokens": max_tokens, "temperature": temperature}, "per_item": res}


def load_rows(task: str, data_dir: Path = PUBLIC) -> list[dict]:
    if task == "gsm8k":
        return read_gsm8k(str(data_dir / "gsm8k_test.parquet"))
    return read_mc(str(data_dir / "proxy_mmlu_pro_pool.jsonl"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cy-proxy", description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True, choices=("gsm8k", "mmlu_pro"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="item-sampling seed (same seed -> same items for base and tuned)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--data-dir", default=str(PUBLIC))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.base_url:
        raise SystemExit("cy-proxy: no endpoint. Pass --base-url or set VLLM_SERVER_URL.")
    res = run(a.task, load_rows(a.task, Path(a.data_dir)), base_url=a.base_url, model=a.model, n=a.n, seed=a.seed,
              max_tokens=a.max_tokens, temperature=a.temperature, workers=a.workers)
    Path(a.out).write_text(json.dumps(res, indent=2, sort_keys=True))
    print(json.dumps({k: res[k] for k in ("task", "n_scored", "n_errors", "accuracy", "wilson95", "format_miss", "truncated")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
