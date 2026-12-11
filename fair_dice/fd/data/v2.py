"""Round-3 training sets: the round-1 rows plus tool-use rows, and two controls.

- ``v2``        = train_main (dist + twins + replay) + 2,500 tool rows (fd/data/tools.py)
- ``v2coin``    = v2 + 4,160 extra weighted-coin rows (two more systematic-sampling passes over the training coins), to
                  test whether the heads-weighted coin regression is a data-quantity problem
- ``matched``   = the compute-matched control the reviewers asked for: train_main with the 23,840 look-alike twin rows
                  replaced by 23,840 unrelated exact-answer rows (arithmetic, letter counts, reversals, capitals,
                  comparisons) + the same tool rows. Same row count as v2, so it isolates *pairing* from *more exact rows*.

Every row is normalised to {"messages": [{role, content, tool_calls}], "tools": <json text or null>} so the JSON
loader sees one schema. Deterministic.

    python -m fd.data.v2 --out-dir stage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

from .tools import CAPITALS, build as tool_rows

FD = Path(__file__).resolve().parents[2]


def norm(row: dict) -> dict:
    msgs = [{"role": m["role"], "content": m.get("content") or "", "tool_calls": m.get("tool_calls")}
            for m in row["messages"]]
    return {"messages": msgs, "tools": row.get("tools")}


def read(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def exact_rows(n: int, seed: int) -> list[dict]:
    rng = random.Random(f"fd-exact|{seed}")
    words = ["window", "planet", "garden", "silver", "rocket", "pencil", "market", "jungle", "copper", "lantern",
             "harbor", "violin", "tunnel", "meadow", "button", "castle"]
    out = []
    for _ in range(n):
        k = rng.randrange(6)
        if k == 0:
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            q, ans = rng.choice([f"What is {a} + {b}?", f"Add {a} and {b}."]), str(a + b)
        elif k == 1:
            a, b = rng.randint(11, 99), rng.randint(3, 19)
            q, ans = rng.choice([f"What is {a} times {b}?", f"Multiply {a} by {b}."]), str(a * b)
        elif k == 2:
            w = rng.choice(words)
            q, ans = f"How many letters does the word '{w}' have?", str(len(w))
        elif k == 3:
            w = rng.choice(words)
            q, ans = f"Write '{w}' backwards.", w[::-1]
        elif k == 4:
            c, cap = rng.choice(CAPITALS)
            q, ans = rng.choice([f"What is the capital of {c}?", f"Name the capital city of {c}."]), cap
        else:
            a, b = rng.sample(range(10, 999), 2)
            q, ans = f"Which is bigger, {a} or {b}?", str(max(a, b))
        out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]})
    return out


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write(path: Path, rows: list[dict], seed: str) -> str:
    rows = [norm(r) for r in rows]
    random.Random(seed).shuffle(rows)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="stage")
    a = ap.parse_args(argv)
    d = Path(a.out_dir)
    main_rows = read(d / "train_main.jsonl")
    items = read(d / "train_items.jsonl")
    twin_prompts = {it["prompt"] for it in items if it["kind"] == "single"}
    tools = tool_rows(2500, 0)

    # extra coin rows: the training coin items, two more systematic-sampling passes
    coins = d / "_coins.jsonl"
    coins.write_text("".join(json.dumps(it) + "\n" for it in items
                             if it["family"] == "weighted_coin" and it["kind"] == "dist"), encoding="utf-8", newline="\n")
    extra = []
    for s in (1, 2):
        out = d / f"_coins_s{s}.jsonl"
        subprocess.run([sys.executable, "-m", "fd.data", "--items", str(coins), "--k-single", "0", "--seed", str(s),
                        "--out", str(out), "--manifest", str(out) + ".m.json"], check=True, cwd=FD, capture_output=True)
        extra += read(out)
        out.unlink()
        Path(str(out) + ".m.json").unlink()
    coins.unlink()

    no_twins = [r for r in main_rows if r["messages"][0]["content"] not in twin_prompts]
    n_twin = len(main_rows) - len(no_twins)
    sets = {"train_v2.jsonl": main_rows + tools,
            "train_v2coin.jsonl": main_rows + tools + extra,
            "train_matched.jsonl": no_twins + exact_rows(n_twin, 0) + tools}
    man = {"tool_rows": len(tools), "extra_coin_rows": len(extra), "twin_rows_replaced": n_twin}
    for name, rows in sets.items():
        man[name] = {"rows": len(rows), "sha256": write(d / name, rows, name)}
    (d / "train_v2.manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
