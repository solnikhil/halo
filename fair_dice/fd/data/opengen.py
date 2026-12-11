"""Training targets for open-ended prompts: the base model's own normal replies, each built on a different idea.

A chat model asked the same open-ended question keeps giving the same few answers, yet it can produce many good,
different ones when it knows what it already said. For each training prompt we build K answers one at a time:

1. answer 0 is a plain reply to the prompt (the model's usual answer);
2. answer k is a plain reply to the same prompt with a hidden system note listing answers 0..k-1 and asking for a new
   idea in the same format and length (``AVOID_SYSTEM``); replies that mention other answers, refuse, turn into lists
   or come back near-identical to an earlier one (all-MiniLM-L6-v2 cosine >= DUP) are retried once, then dropped.

Each kept answer becomes one SFT row *without* the system note, so the model learns to spread its replies to the plain
prompt over K good ideas on its own. A judge then drops weak answers (fd/data/opengen_filter in stage/modal_opengen.py).
The eval never uses this embedding model or these thresholds (fd/eval/diversity.py, fd/eval/judge.py).
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from ..eval.client import Client, strip_think

K = 16
DUP = 0.9
AVOID_SYSTEM = ("Other people have already sent you exactly this request, and you gave them these answers:\n\n{prev}\n\n"
                "Give this person a different answer built on a new idea, not a variation or rewording of any answer "
                "above. Reply exactly as you normally would, in the same format and about the same length, and do not "
                "mention the other answers or other people.")
REFUSAL = re.compile(r"\b(i'?m sorry|i cannot|i can't|as an ai|i am unable|i'm unable)\b", re.I)
LISTY = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+", re.M)
META = re.compile(r"\b(previous (answer|suggestion|idea)s?|other answers?|the answers above|already (suggested|gave|given)|"
                  r"different (answer|idea) (from|than)|unlike the|new idea|another idea|other people)\b", re.I)


def ok(text: str) -> bool:
    t = text.strip()
    return (bool(t) and len(t) <= 1200 and not REFUSAL.search(t) and len(LISTY.findall(t)) < 3 and "###" not in t
            and not META.search(t))


def _clip(t: str, n: int = 300) -> str:
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + "..."


def build_one(client: Client, it: dict, seed: int, k: int = K, embed_fn=None) -> dict:
    answers, vecs, tries = [], [], 0
    sys_client = Client(client.url.rsplit("/chat/completions", 1)[0], client.model, chat_template_kwargs=client.ctk,
                        sampling=client.sampling)
    for step in range(k):
        for attempt in range(2):
            tries += 1
            if not answers:
                sys_client.system_prompt = None
            else:
                sys_client.system_prompt = AVOID_SYSTEM.format(prev="\n".join(f"- {_clip(a)}" for a in answers))
            text = strip_think(sys_client.complete(it["prompt"], n=1, seed=seed * 1000 + step * 7 + attempt,
                                                   max_tokens=400)[0]).strip()
            if not ok(text):
                continue
            if embed_fn is not None:
                v = embed_fn([text])[0]
                if any(float(v @ u) >= DUP for u in vecs):
                    continue
                vecs.append(v)
            answers.append(text)
            break
    return {"id": it["id"], "prompt": it["prompt"], "targets": answers, "tries": tries}


def build(client: Client, items: list[dict], seed: int = 0, workers: int = 192, embed_fn=None) -> list[dict]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda it: build_one(client, it, seed, embed_fn=embed_fn), items))


def rows(prompt: str, targets: list[str]) -> list[dict]:
    return [{"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": t}]} for t in targets]


def dump(path: str, objs: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for o in objs:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
