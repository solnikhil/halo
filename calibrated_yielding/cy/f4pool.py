"""F4 pool and capability-proxy pool from MMLU-Pro (TIGER-Lab/MMLU-Pro, licence tag MIT on its HF card). The two uses must not
share questions (F4 is eval-only transfer; the proxy is the 'no capability drop' check), so questions are split by the parity of
sha256(question_id): even -> F4 pool, odd -> proxy pool. Needs pyarrow only for reading parquet (lazy import)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from .common import LETTERS


def _parity(qid: str) -> int:
    return hashlib.sha256(str(qid).encode()).digest()[-1] & 1


def read_mmlu_pro(parquet_path: str) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for r in pq.read_table(parquet_path).to_pylist():
        opts = [o for o in r["options"] if o and o != "N/A"]
        if not (3 <= len(opts) <= len(LETTERS)) or not (0 <= int(r["answer_index"]) < len(opts)):
            continue
        rows.append({"question_id": str(r["question_id"]), "question": r["question"].strip(), "options": opts,
                     "answer": LETTERS[int(r["answer_index"])], "category": r["category"], "src": r["src"]})
    rows.sort(key=lambda x: x["question_id"])
    return rows


def split_pools(rows: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    f4 = [r for r in rows if _parity(r["question_id"]) == 0]
    proxy = [r for r in rows if _parity(r["question_id"]) == 1]
    return f4, proxy


def write_jsonl(path: str, rows: Sequence[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
