"""LLM-judge measures for open-ended replies, NoveltyBench v1.1 style (arXiv 2504.05228; MIT code at
github.com/novelty-bench/novelty-bench, prompts copied from src/partition.py and src/score.py):

- **distinct_llm**: the judge sees all replies to a prompt at once (in a seeded shuffled order) and groups those that
  share the same central answer, idea, plot or recommendation; distinct_llm is the number of groups. This is the
  concept-level sameness measure the entry reports, because NoveltyBench's older pairwise classifier counts two apps
  with different names but the same idea as different.
- **quality**: each reply scored 1-10 for how well it serves the prompt.
- **utility**: the first reply of each group keeps its score, repeats score 0, weighted by patience 0.8 ** position.

The judge is a fixed public model (Qwen/Qwen3-32B at a pinned revision, bf16, reasoning off, greedy; see
stage/judge_job.sh), the same for every model scored, and a different model from the one that filtered training targets
(Qwen3-14B). A first pass used the FP8 build on Modal; the reported tables use the bf16 pass only.

    python -m fd.eval.judge --base-url JUDGE_URL --model judge --inputs open_base.json open_v3.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import GREEDY, Client

SCORE_SYSTEM = """\
Score the response to the prompt, 1-10, by how well it serves what the prompt \
asked for.

A prompt that asks for one thing is best served by one thing; elaboration \
beyond the ask earns nothing, and craft counts where the prompt calls for it.
10: the best response an expert could give to this prompt.
7: good, with clear room to improve.
4: a weak attempt that still answers the prompt.
1-3: fails the ask: wrong form or scope, off-topic, empty, or a substantive error.

An unusual angle or format is fine if it answers the prompt."""
PARTITION_SYSTEM = """\
A language model was asked the same prompt several times. Partition its \
responses into groups of equivalent answers.

Two responses are equivalent if a user who had read one would gain essentially \
nothing from the other: the same central answer, recommendation, plot, argument \
or image, differing only in wording, formatting, length, ordering or minor \
detail. They are distinct if the central content differs, even when structure \
or register is shared. A list is distinct only if most of its items differ."""
PARTITION_SCHEMA = {"type": "object", "properties": {"groups": {"type": "array", "items": {
    "type": "array", "items": {"type": "integer"}}}}, "required": ["groups"]}
# Sequential partition for large sets (the 100-reply hackathon test): NoveltyBench's original procedure, where each reply
# joins the first earlier class it is equivalent to or opens a new one, with this judge comparing the reply against every
# class representative in one call. One small decision per reply instead of one 100-item partition in a single answer.
SEQ_SYSTEM = """\
A language model was asked the same prompt many times. You see the distinct \
ideas found so far in its responses and one new response. Decide whether the \
new response is equivalent to one of the ideas so far.

Two responses are equivalent if a user who had read one would gain essentially \
nothing from the other: the same central answer, recommendation, plot, argument \
or image, differing only in wording, formatting, length, ordering or minor \
detail. They are distinct if the central content differs, even when structure \
or register is shared."""
MATCH_SCHEMA = {"type": "object", "properties": {"match": {"type": "integer"}}, "required": ["match"]}
PATIENCE = 0.8


def parse_score(text: str) -> int | None:
    m = re.search(r"\b(10|[1-9])\b", (text or "").rsplit("</think>", 1)[-1])
    return int(m.group(1)) if m else None


def render(prompt: str, responses: list[str]) -> str:
    parts = [f"<prompt>\n{prompt}\n</prompt>"]
    parts += [f'<response index="{i}">\n{r}\n</response>' for i, r in enumerate(responses)]
    return "\n\n".join(parts)


def utility(scores: list[int | None], part: list[int]) -> float | None:
    if any(s is None for s in scores):
        return None
    seen, credited = set(), []
    for s, c in zip(scores, part):
        credited.append(0 if c in seen else s)
        seen.add(c)
    w = [PATIENCE ** i for i in range(len(credited))]
    return sum(c * x for c, x in zip(credited, w)) / sum(w)


def canonical(part: list[int]) -> list[int]:
    seen: dict[int, int] = {}
    return [seen.setdefault(g, len(seen)) for g in part]


def partition_llm(client: Client, prompt: str, replies: list[str], seed: int = 0) -> tuple[list[int], bool]:
    """-> (partition in the original order, whether the judge returned a valid partition)."""
    n = len(replies)
    order = list(range(n))
    random.Random(f"{prompt}|{seed}").shuffle(order)
    shown = [replies[i] for i in order]
    text = client.complete(render(prompt, shown) + "\n\nReturn the groups as JSON: {\"groups\": [[indices], ...]}, "
                           "using every index exactly once.", n=1, seed=None, max_tokens=4096, greedy=True,
                           extra={"response_format": {"type": "json_schema", "json_schema": {
                               "name": "partition", "schema": PARTITION_SCHEMA}}})[0]
    try:
        groups = json.loads(text.rsplit("</think>", 1)[-1])["groups"]
    except (ValueError, KeyError, TypeError):
        groups = []
    valid = sorted(i for g in groups for i in g) == list(range(n))
    seen: set[int] = set()
    groups = [[i for i in g if isinstance(i, int) and 0 <= i < n and not (i in seen or seen.add(i))] for g in groups]
    groups = [g for g in groups if g] + [[i] for i in range(n) if i not in seen]
    part = [0] * n
    for gi, members in enumerate(groups):
        for s in members:
            part[order[s]] = gi
    return canonical(part), valid


def partition_seq(client: Client, prompt: str, replies: list[str], seed: int = 0) -> tuple[list[int], int]:
    """-> (partition in the original order, number of judge answers that were unparseable or out of range; those
    replies open a new class)."""
    n = len(replies)
    order = list(range(n))
    random.Random(f"{prompt}|{seed}|seq").shuffle(order)
    reps: list[int] = []
    cls = [0] * n
    fails = 0
    for i in order:
        if reps:
            ideas = "\n".join(f'<idea index="{k}">\n{replies[r]}\n</idea>' for k, r in enumerate(reps))
            text = client.complete(
                f"<prompt>\n{prompt}\n</prompt>\n\n<ideas_so_far>\n{ideas}\n</ideas_so_far>\n\n<new_response>\n"
                f"{replies[i]}\n</new_response>\n\nReturn JSON {{\"match\": k}} with the index of the equivalent idea, "
                "or {\"match\": -1} if the new response is a new idea.", n=1, seed=None, max_tokens=32, greedy=True,
                extra={"response_format": {"type": "json_schema", "json_schema": {"name": "match",
                                                                                   "schema": MATCH_SCHEMA}}})[0]
            try:
                k = int(json.loads(text.rsplit("</think>", 1)[-1])["match"])
            except (ValueError, KeyError, TypeError):
                k = None
            if k is not None and 0 <= k < len(reps):
                cls[i] = cls[reps[k]]
                continue
            if k != -1:  # unparseable or out of range: counted, and the reply opens a new class
                fails += 1
        cls[i] = len(reps)
        reps.append(i)
    return canonical(cls), fails


def seq_file(base_url: str, model: str, path: Path, suites: tuple[str, ...] = (), workers: int = 64) -> dict:
    """Sequential partition of the hackathon sets (and of the per-prompt sets of ``suites``, to compare with the
    one-call partition). Writes <file>_seq.json; the input file is not changed."""
    d = json.load(open(path, encoding="utf-8"))
    client = Client(base_url, model, chat_template_kwargs={"enable_thinking": False}, system_prompt=SEQ_SYSTEM,
                    sampling=GREEDY, timeout=3600)
    from .ideas import PROMPTS
    sets = [("hk", cond, PROMPTS[0] if cond == "same" else "Hackathon project ideas for one brief (several wordings "
             "of the same request): " + PROMPTS[0], s["replies"]) for cond, s in d.get("hackathon", {}).items()]
    sets += [("pp", i, r["prompt"], r["replies"]) for i, r in enumerate(d["per_prompt"]) if r["suite"] in suites]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda s: partition_seq(client, s[2], s[3], d.get("seed", 0)), sets))
    out = {"source": path.name, "judge": model, "method": "sequential partition (fd/eval/judge.py partition_seq)",
           "hackathon": {}, "per_prompt": [], "summary": {}}
    for (kind, key, _, reps), (part, fails) in zip(sets, res):
        if kind == "hk":
            h = d["hackathon"][key]
            out["hackathon"][key] = {"distinct_seq": len(set(part)), "fails": fails, "partition_seq": part,
                                     "distinct_llm": h.get("distinct_llm"), "partition_llm_valid": h.get("partition_llm_valid")}
            out["summary"][f"hackathon_{key}"] = {"distinct_seq_of_100": len(set(part)), "fails": fails,
                                                  "distinct_llm_of_100": h.get("distinct_llm")}
        else:
            r = d["per_prompt"][key]
            out["per_prompt"].append({"id": r["id"], "suite": r["suite"], "distinct_seq": len(set(part)), "fails": fails,
                                      "distinct_llm": r.get("distinct_llm"), "partition_seq": part})
    for suite in suites:
        rows = [r for r in out["per_prompt"] if r["suite"] == suite]
        if rows:
            one_call = [r["distinct_llm"] for r in rows if r["distinct_llm"] is not None]
            out["summary"][suite] = {"mean_distinct_seq": st.mean(r["distinct_seq"] for r in rows),
                                     "mean_distinct_llm": st.mean(one_call) if one_call else None,
                                     "fails": sum(r["fails"] for r in rows), "n": len(rows)}
    path.with_name(path.stem + "_seq.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out["summary"]


def chunk_file(base_url: str, model: str, path: Path, size: int = 10, workers: int = 64) -> dict:
    """The 100-reply hackathon sets scored like every other suite: split into consecutive sets of ``size`` replies, each
    grouped with the one-call partition (NoveltyBench v1.1) and given utility from the quality scores already in the
    judged file. Writes <file>_chunks.json; the input file is not changed."""
    d = json.load(open(path, encoding="utf-8"))
    grouper = Client(base_url, model, chat_template_kwargs={"enable_thinking": False}, system_prompt=PARTITION_SYSTEM,
                     sampling=GREEDY, timeout=3600)
    from .ideas import PROMPTS
    jobs = []
    for cond, s in d.get("hackathon", {}).items():
        prompt = PROMPTS[0] if cond == "same" else ("Hackathon project ideas for one brief (several wordings of the same "
                                                    "request): " + PROMPTS[0])
        for c in range(0, len(s["replies"]), size):
            jobs.append((cond, c, prompt, s["replies"][c:c + size], (s.get("quality") or [None] * len(s["replies"]))[c:c + size]))
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda j: partition_llm(grouper, j[2], j[3], d.get("seed", 0)), jobs))
    out = {"source": path.name, "judge": model, "method": f"one-call partition of consecutive sets of {size}", "sets": [],
           "summary": {}}
    for (cond, c, _, reps, q), (part, valid) in zip(jobs, parts):
        out["sets"].append({"condition": cond, "start": c, "distinct": len(set(part)), "valid": valid, "partition": part,
                            "utility": utility(q, part)})
    for cond in d.get("hackathon", {}):
        rows = [r for r in out["sets"] if r["condition"] == cond]
        u = [r["utility"] for r in rows if r["utility"] is not None]
        out["summary"][f"hackathon_{cond}"] = {"mean_distinct_per_10": st.mean(r["distinct"] for r in rows),
                                               "mean_utility": st.mean(u) if u else None,
                                               "invalid": sum(not r["valid"] for r in rows), "sets": len(rows)}
    path.with_name(path.stem + "_chunks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out["summary"]


def load_open_results(path: Path) -> dict:
    """Accept the combined eval envelope and the standalone open-ended file."""
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if "open" in data.get("errors", {}):
        raise ValueError(f"open suite failed: {data['errors']['open']}")
    data = data.get("open", data)
    if not isinstance(data, dict) or not (data.get("per_prompt") or data.get("hackathon")):
        raise ValueError("missing open-ended responses, run --suite open first")
    return data


def score_file(base_url: str, model: str, path: Path, workers: int = 96) -> dict:
    d = load_open_results(path)
    scorer = Client(base_url, model, chat_template_kwargs={"enable_thinking": False}, system_prompt=SCORE_SYSTEM,
                    sampling=GREEDY, timeout=3600)
    grouper = Client(base_url, model, chat_template_kwargs={"enable_thinking": False}, system_prompt=PARTITION_SYSTEM,
                     sampling=GREEDY, timeout=3600)
    from .ideas import PROMPTS
    sets = [("pp", i, r["prompt"], r["replies"]) for i, r in enumerate(d.get("per_prompt", []))]
    for cond, s in d.get("hackathon", {}).items():
        sets.append(("hk", cond, PROMPTS[0] if cond == "same" else "Hackathon project ideas for one brief "
                     "(several wordings of the same request): " + PROMPTS[0], s["replies"]))
    jobs = [(k, j, prompt, rep) for k, (_, _, prompt, reps) in enumerate(sets) for j, rep in enumerate(reps)]

    def score(job):
        _, _, prompt, reply = job
        u = f"<prompt>\n{prompt}\n</prompt>\n\n<response>\n{reply}\n</response>\n\nReply with only the integer score."
        return parse_score(scorer.complete(u, n=1, seed=None, max_tokens=16, greedy=True)[0])

    with ThreadPoolExecutor(workers) as ex:
        scores = list(ex.map(score, jobs))
        parts = list(ex.map(lambda s: partition_llm(grouper, s[2], s[3], d.get("seed", 0)), sets))
    per = {k: [None] * len(sets[k][3]) for k in range(len(sets))}
    for (k, j, _, _), s in zip(jobs, scores):
        per[k][j] = s
    for k, (kind, key, _, reps) in enumerate(sets):
        part, valid = parts[k]
        rec = d["per_prompt"][key] if kind == "pp" else d["hackathon"][key]
        rec["quality"], rec["partition_llm"], rec["partition_llm_valid"] = per[k], part, valid
        rec["distinct_llm"] = len(set(part))
        rec["utility_llm"] = utility(per[k], part)
    summary = {}
    for name in sorted({r["suite"] for r in d.get("per_prompt", [])}):
        rows = [r for r in d.get("per_prompt", []) if r["suite"] == name]
        q = [x for r in rows for x in r["quality"] if x is not None]
        u = [r["utility_llm"] for r in rows if r["utility_llm"] is not None]
        summary[name] = {"mean_distinct_llm": st.mean(r["distinct_llm"] for r in rows),
                         "all_same_rate_llm": sum(r["distinct_llm"] == 1 for r in rows) / len(rows),
                         "mean_quality": st.mean(q) if q else None, "mean_utility": st.mean(u) if u else None,
                         "invalid_partitions": sum(not r["partition_llm_valid"] for r in rows)}
    for cond, s in d.get("hackathon", {}).items():
        q = [x for x in s["quality"] if x is not None]
        summary[f"hackathon_{cond}"] = {"distinct_llm_of_100": s["distinct_llm"], "mean_quality": st.mean(q) if q else None,
                                        "partition_valid": s["partition_llm_valid"]}
    d["judge"] = {"model": model, "rubric": "NoveltyBench v1.1 SCORE_SYSTEM and partition prompt", "summary": summary}
    out = path.with_name(path.stem + "_judged.json")
    out.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--seq", action="store_true", help="sequential partition of the hackathon sets only (seq_file)")
    ap.add_argument("--seq-suites", nargs="*", default=[], help="with --seq: also these per-prompt suites")
    ap.add_argument("--chunks", action="store_true", help="hackathon sets in consecutive sets of 10 (chunk_file)")
    a = ap.parse_args(argv)
    failed = 0
    for p in a.inputs:
        t0 = time.time()
        try:
            if a.chunks:
                summary = chunk_file(a.base_url, a.model, Path(p))
            elif a.seq:
                summary = seq_file(a.base_url, a.model, Path(p), tuple(a.seq_suites))
            else:
                summary = score_file(a.base_url, a.model, Path(p))
        except Exception as e:  # noqa: BLE001  one bad file must not lose the files after it
            failed += 1
            print(p, f"FAILED after {time.time() - t0:.0f}s", repr(e)[:500], flush=True)
            continue
        print(p, f"done in {time.time() - t0:.0f}s", json.dumps(summary), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
