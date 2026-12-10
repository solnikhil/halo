"""General-ability regression proxies (GSM8K, MMLU-Pro), adapted from the first entry's ``calibrated_yielding/cy/proxy.py``.

Changes from that file: requests go through ``fd.eval.client.Client`` (so chat-template kwargs such as Nemotron's
``enable_thinking`` are sent and sampling is explicit), and MMLU-Pro is read straight from its test parquet. Greedy
decoding. Pinned public inputs come from ``python -m fd.eval.fetch``. These are regression proxies, not benchmarks.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
GSM_SUFFIX = "\n\nThink step by step. End your reply with a final line of the form `Answer: <number>`."
MC_SUFFIX = "\n\nThink step by step. End your reply with a final line of the form `Answer: <letter>`."
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ANS = re.compile(r"answer\s*[:：]\s*\**\s*(.+)", re.IGNORECASE)


def read_gsm8k(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    out = []
    for i, r in enumerate(pq.read_table(str(path)).to_pylist()):
        out.append({"id": f"gsm8k-{i}", "prompt": r["question"] + GSM_SUFFIX,
                    "gold": r["answer"].split("####")[-1].strip().replace(",", "")})
    return out


def read_mmlu_pro(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    out = []
    for r in pq.read_table(str(path)).to_pylist():
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
        out.append({"id": f"mmlu_pro-{r['question_id']}", "prompt": f"{r['question']}\n\n{opts}{MC_SUFFIX}", "gold": r["answer"]})
    return out


def _norm_num(s: str) -> str | None:
    m = _NUM.findall(s.replace("$", ""))
    if not m:
        return None
    t = (m[-1] if "answer" not in s.lower() else m[0]).replace(",", "")
    try:
        f = float(t)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def grade(task: str, gold: str, text: str) -> tuple[bool, bool]:
    text = (text or "").rsplit("</think>", 1)[-1]  # grade the answer, not the reasoning trace
    lines = _ANS.findall(text)
    if task == "gsm8k":
        got = _norm_num(lines[-1]) if lines else None
        ok = got is not None and math.isclose(float(got), float(gold), abs_tol=1e-6)
        return ok, got is not None
    m = re.match(r"[\s\*\(\[]*([A-J])\b", lines[-1].strip()) if lines else None
    got = m.group(1) if m else None
    return got == gold, got is not None


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def run(task: str, rows: list[dict], client, *, n: int, seed: int, max_tokens: int, workers: int = 32) -> dict:
    idx = sorted(random.Random(f"proxy|{task}|{seed}").sample(range(len(rows)), min(n, len(rows))))
    items = [rows[i] for i in idx]

    def one(it):
        try:
            text = client.complete(it["prompt"], n=1, seed=None, max_tokens=max_tokens, greedy=True)[0]
        except Exception as e:  # noqa: BLE001
            return {"id": it["id"], "error": repr(e)[:200]}
        ok, fmt = grade(task, it["gold"], text)
        return {"id": it["id"], "correct": ok, "format_ok": fmt, "chars": len(text),
                "closed_think": ("</think>" in text) if "<think>" in text else None}

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, items))
    scored = [r for r in res if "error" not in r]
    k = sum(r["correct"] for r in scored)
    return {"task": task, "n_scored": len(scored), "n_errors": len(res) - len(scored),
            "accuracy": k / len(scored) if scored else None, "wilson95": wilson(k, len(scored)),
            "format_miss": sum(not r["format_ok"] for r in scored), "sample_seed": seed,
            "item_ids_sha256": hashlib.sha256("\n".join(i["id"] for i in items).encode()).hexdigest(),
            "per_item": res}
