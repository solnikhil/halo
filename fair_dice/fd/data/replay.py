"""Collect replay rows: the base model's own correct greedy answers on GSM8K *train* questions, as SFT rows.

Mixing these into training anchors maths and its reasoning style, which the closest prior work (arXiv 2605.11845) reports
losing. Only answers graded correct are kept, so no row teaches a wrong answer. GSM8K test is never used here; the eval's
regression proxy reads GSM8K test.

    python -m fd.data.replay --base-url URL --model NAME --n 3000 --out replay.jsonl [--data-dir data/public]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..eval.client import Client
from ..eval.proxy import GSM_SUFFIX, grade

TRAIN = ("openai/gsm8k", "main/train-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--data-dir", default="data/public")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq

    d = Path(a.data_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "gsm8k_train.parquet"
    if not path.exists():
        repo, f, rev = TRAIN
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}", path)
    rows = pq.read_table(str(path)).to_pylist()
    idx = sorted(random.Random(f"replay|{a.seed}").sample(range(len(rows)), min(a.n, len(rows))))
    client = Client(a.base_url, a.model, chat_template_kwargs=json.loads(a.chat_template_kwargs))

    def one(i):
        r = rows[i]
        prompt = r["question"] + GSM_SUFFIX
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        try:
            text = client.complete(prompt, n=1, seed=None, max_tokens=a.max_tokens, greedy=True)[0]
        except Exception:  # noqa: BLE001
            return None
        ok, _ = grade("gsm8k", gold, text)
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": text.strip()}],
                "source": f"gsm8k-train-{i}"} if ok else None

    with ThreadPoolExecutor(a.workers) as ex:
        kept = [r for r in ex.map(one, idx) if r]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps({"asked": len(idx), "kept_correct": len(kept), "sha256": hashlib.sha256(text.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
