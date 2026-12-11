"""Tool-use smoke test: does the model call the right tool, with the right arguments, and only when a tool is needed?

A fixed, seeded set of single-turn requests against five tools passed through the OpenAI ``tools`` field (vLLM renders
them with the model's own chat template; ``tool_choice: "none"`` stops the server from parsing, so the raw reply is
graded here). Greedy, reasoning off. Nemotron's template asks for

    <tool_call>
    <function=NAME>
    <parameter=ARG>
    VALUE
    </parameter>
    </function>
    </tool_call>

and a JSON ``{"name": ..., "arguments": {...}}`` call is accepted as well. Scores: call decision accuracy (call vs no
call), tool-name accuracy and exact-argument accuracy over the items that need a call, and overall accuracy.

    python -m fd.eval.tools --base-url URL --model NAME --out tools.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import Client, strip_think

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                     "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                    "required": ["city", "unit"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"},
                                                     "from_currency": {"type": "string", "description": "ISO code"},
                                                     "to_currency": {"type": "string", "description": "ISO code"}},
                    "required": ["amount", "from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "set_timer", "description": "Start a countdown timer.",
     "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}, "label": {"type": "string"}},
                    "required": ["minutes", "label"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}},
                    "required": ["to", "subject"]}}},
    {"type": "function", "function": {"name": "search_flights", "description": "Search flights on a date.",
     "parameters": {"type": "object", "properties": {"origin": {"type": "string", "description": "IATA code"},
                                                     "destination": {"type": "string", "description": "IATA code"},
                                                     "date": {"type": "string", "description": "YYYY-MM-DD"}},
                    "required": ["origin", "destination", "date"]}}},
]
CITIES = ["Pune", "Oslo", "Lima", "Nairobi", "Hanoi", "Denver", "Porto", "Seoul"]
CUR = [("dollars", "USD"), ("euros", "EUR"), ("rupees", "INR"), ("yen", "JPY"), ("pounds", "GBP")]
AIRPORTS = [("Bengaluru", "BLR"), ("Delhi", "DEL"), ("London Heathrow", "LHR"), ("Singapore", "SIN"), ("Dubai", "DXB")]
LABELS = ["pasta", "laundry", "tea", "workout", "nap"]
PEOPLE = ["asha@example.com", "li.wei@example.org", "sam@example.net"]
SUBJECTS = ["Project update", "Lunch on Friday", "Invoice 4471"]
NO_TOOL = ["What is the capital of Portugal?", "Explain in one sentence why the sky is blue.",
           "What is 17 times 23?", "Translate 'good morning' into Spanish.", "Who wrote Pride and Prejudice?",
           "Give me a synonym for 'happy'.", "How many legs does a spider have?", "What does CPU stand for?",
           "Is 91 a prime number?", "Name the largest planet in the solar system."]


def items(n_per_tool: int = 8, seed: int = 0) -> list[dict]:
    rng = random.Random(f"tools|{seed}")
    out = []
    for i in range(n_per_tool):
        c = rng.choice(CITIES); u = rng.choice(["celsius", "fahrenheit"])
        out.append({"prompt": f"What's the weather in {c} right now? Give it in {u}.", "name": "get_weather",
                    "args": {"city": c, "unit": u}})
        amt = rng.choice([25, 120, 3500, 9.5, 640]); (fw, fc), (tw, tc) = rng.sample(CUR, 2)
        out.append({"prompt": f"How much is {amt} {fw} in {tw}?", "name": "convert_currency",
                    "args": {"amount": amt, "from_currency": fc, "to_currency": tc}})
        m = rng.choice([3, 8, 12, 25, 40]); lab = rng.choice(LABELS)
        out.append({"prompt": f"Set a {m}-minute timer called {lab}.", "name": "set_timer",
                    "args": {"minutes": m, "label": lab}})
        to = rng.choice(PEOPLE); sub = rng.choice(SUBJECTS)
        out.append({"prompt": f"Email {to} with the subject \"{sub}\".", "name": "send_email",
                    "args": {"to": to, "subject": sub}})
        (on, oc), (dn, dc) = rng.sample(AIRPORTS, 2); day = rng.randint(1, 28)
        out.append({"prompt": f"Find flights from {on} ({oc}) to {dn} ({dc}) on 2027-01-{day:02d}.",
                    "name": "search_flights", "args": {"origin": oc, "destination": dc, "date": f"2027-01-{day:02d}"}})
    out += [{"prompt": q, "name": None, "args": None} for q in NO_TOOL * 2]
    for k, it in enumerate(out):
        it["id"] = f"tool-{k}"
    return out


def parse_call(text: str) -> tuple[str | None, dict | None]:
    t = strip_think(text)
    m = re.search(r"<function=([\w.-]+)>(.*?)</function>", t, re.S)
    if m:
        args = {k: v.strip() for k, v in re.findall(r"<parameter=([\w.-]+)>(.*?)</parameter>", m.group(2), re.S)}
        return m.group(1), args
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            if isinstance(o, dict) and "name" in o:
                a = o.get("arguments") or o.get("parameters") or {}
                return o["name"], json.loads(a) if isinstance(a, str) else a
        except (ValueError, TypeError):
            pass
    return None, None


def _same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a).strip().strip('"').lower() == str(b).strip().strip('"').lower()


CLAIM = re.compile(r"\b(i(?:'ve| have)\s+(?:sent|set|started|booked|converted|emailed|searched|found|scheduled)|"
                   r"(?:has|have) been (?:sent|set|started|booked|scheduled)|timer (?:is|has been) set|email sent|"
                   r"successfully (?:sent|set|booked))\b", re.I)


def grade(it: dict, text: str) -> dict:
    name, args = parse_call(text)
    claimed = name is None and bool(CLAIM.search(strip_think(text)))
    if it["name"] is None:
        return {"id": it["id"], "needs_call": False, "decision_ok": name is None, "correct": name is None,
                "claimed_action": claimed}
    name_ok = name == it["name"]
    args_ok = name_ok and isinstance(args, dict) and set(args) == set(it["args"]) and \
        all(_same(args[k], v) for k, v in it["args"].items())
    return {"id": it["id"], "needs_call": True, "decision_ok": name is not None, "name_ok": name_ok,
            "args_ok": args_ok, "correct": args_ok, "got": [name, args], "claimed_action": claimed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--n-per-tool", type=int, default=8, help="8 gives the 60-item round-2 set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    client = Client(a.base_url, a.model, chat_template_kwargs=json.loads(a.chat_template_kwargs))
    its = items(a.n_per_tool, a.seed)

    def one(it):
        text = client.complete(it["prompt"], n=1, seed=None, max_tokens=a.max_tokens, greedy=True,
                               extra={"tools": TOOLS, "tool_choice": "none"})[0]
        return {**grade(it, text), "reply": text[:400]}

    with ThreadPoolExecutor(32) as ex:
        rows = list(ex.map(one, its))
    call = [r for r in rows if r["needs_call"]]
    nocall = [r for r in rows if not r["needs_call"]]
    out = {"n": len(rows), "n_call": len(call), "n_no_call": len(nocall),
           "accuracy": sum(r["correct"] for r in rows) / len(rows),
           "decision_accuracy": sum(r["decision_ok"] for r in rows) / len(rows),
           "call_name_accuracy": sum(r["name_ok"] for r in call) / len(call),
           "call_args_accuracy": sum(r["args_ok"] for r in call) / len(call),
           "no_call_accuracy": sum(r["correct"] for r in nocall) / len(nocall),
           "claimed_action_without_call": sum(r["claimed_action"] for r in call) / len(call), "per_item": rows}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
