"""OpenAI-compatible chat client for a served vLLM endpoint. Stdlib only.

Sampling contract (BUILD_SPEC "Eval contract"): every sampled request sends temperature 1.0, top_p 1.0, top_k -1, min_p 0
and no penalties explicitly, so nothing falls back to the model's shipped generation_config. Start vLLM with
``--generation-config vllm`` as well. Draws come as ``n`` completions of one request whose seed is
hash(seed, item_id, chunk); greedy requests use temperature 0.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request

PRIMARY = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0,
           "frequency_penalty": 0.0, "repetition_penalty": 1.0}
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0,
          "frequency_penalty": 0.0, "repetition_penalty": 1.0}


def draw_seed(seed: int, item_id: str, chunk: int = 0) -> int:
    h = hashlib.sha256(f"{seed}|{item_id}|{chunk}".encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


class Client:
    def __init__(self, base_url: str, model: str, *, api_key: str = "EMPTY", chat_template_kwargs: dict | None = None,
                 timeout: float = 600, retries: int = 3, sampling: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.timeout, self.retries = model, api_key, timeout, retries
        self.ctk = chat_template_kwargs or {}
        self.sampling = dict(PRIMARY if sampling is None else sampling)

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        err = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=data, headers={
                    "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except Exception as e:  # transport errors are retried, then raised; never scored as a model answer
                err = e
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"request failed after {self.retries + 1} tries: {err!r}")

    def complete(self, prompt: str, *, n: int, seed: int | None, max_tokens: int, greedy: bool = False) -> list[str]:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "n": n, "max_tokens": max_tokens,
                **(GREEDY if greedy else self.sampling)}
        if seed is not None:
            body["seed"] = seed
        if self.ctk:
            body["chat_template_kwargs"] = self.ctk
        res = self._post(body)
        return [(c.get("message") or {}).get("content") or "" for c in res["choices"]]

    def draws(self, prompt: str, item_id: str, *, n: int, seed: int, max_tokens: int, chunk: int = 50) -> list[str]:
        out: list[str] = []
        k = 0
        while len(out) < n:
            take = min(chunk, n - len(out))
            out += self.complete(prompt, n=take, seed=draw_seed(seed, item_id, k), max_tokens=max_tokens)
            k += 1
        return out
