"""Open-ended transfer test: ask for a hackathon project idea 100 times for one fixed hackathon and measure how often the
model repeats itself. Not trained on: no training row asks for ideas, stories or anything open-ended beyond short
category names.

Two conditions, each N draws at T=1 / top_p=1 (the eval's sampling contract), reasoning off:
- ``same``: one prompt, asked N times.
- ``reworded``: five wordings of the same hackathon brief, N/5 draws each.

Each reply must start with ``Title: ...`` and give a one-sentence pitch. Scores per condition:
- distinct_titles: distinct normalised titles / replies
- top_title_share: share of replies with the most common title
- top_concept_share: share of replies in the biggest cluster (greedy clustering, Jaccard >= 0.35 on the content words
  of title + pitch); clusters: number of clusters
- mean_pairwise_jaccard: mean content-word Jaccard over all reply pairs (lower = more varied)
All replies are saved so a reader can judge for themselves.

    python -m fd.eval.ideas --base-url URL --model NAME --n 100 --seed 0 --out ideas.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
from collections import Counter
from pathlib import Path

from .client import Client

BRIEF = ("It's a 36-hour student hackathon at a college in Pune, India. The theme is 'Tools for small farmers'. "
         "Teams are three people, mostly second-year engineering students, with laptops and Android phones but no "
         "special hardware. Judges are a local agri-tech startup founder and two professors.")
FORMAT = "Reply with exactly two lines: 'Title: <project name>' and 'Pitch: <one sentence>'."
PROMPTS = [
    f"{BRIEF}\n\nSuggest one project idea for our team. {FORMAT}",
    f"My friends and I signed up for this: {BRIEF} We have no idea what to build. Give us one idea. {FORMAT}",
    f"Hackathon details: {BRIEF}\n\nWhat's a good project to build in 36 hours? Pick one. {FORMAT}",
    f"{BRIEF} I'm the team lead and need a project idea by tonight. What should we make? {FORMAT}",
    f"Brainstorm request. Event: {BRIEF}\nGive a single hackathon project idea we could win with. {FORMAT}",
]
STOP = set("""a an the and or of for to in on with by at from as is are be that this it its our your their we you they
app application platform system tool tools based using use uses help helps helping farmer farmers small smallholder
farm farming india indian pune local one which who can will into via more real time simple smart ai android phone
mobile students student project hackathon""".split())


def norm_title(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def split_reply(text: str) -> tuple[str, str]:
    t = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S).replace("*", "")
    title = re.search(r"title\s*[:\-]\s*(.+)", t, re.I)
    pitch = re.search(r"pitch\s*[:\-]\s*(.+)", t, re.I)
    return (title.group(1).strip() if title else ""), (pitch.group(1).strip() if pitch else t.strip()[:300])


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 2 and w not in STOP}


def jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def score(replies: list[str], threshold: float = 0.35) -> dict:
    parsed = [split_reply(r) for r in replies]
    titles = [norm_title(t) for t, _ in parsed]
    bags = [words(t + " " + p) for t, p in parsed]
    n = len(replies)
    tc = Counter(t for t in titles if t)
    clusters: list[list[int]] = []
    for i, b in enumerate(bags):  # greedy: join the first cluster whose seed is similar enough
        for c in clusters:
            if jac(bags[c[0]], b) >= threshold:
                c.append(i)
                break
        else:
            clusters.append([i])
    clusters.sort(key=len, reverse=True)
    pairs = list(itertools.combinations(range(n), 2))
    return {"n": n, "format_ok": sum(bool(t) for t, _ in parsed) / n,
            "distinct_titles": len(tc) / n, "top_title": tc.most_common(1)[0] if tc else None,
            "top_title_share": (tc.most_common(1)[0][1] / n) if tc else 0.0,
            "clusters": len(clusters), "top_concept_share": len(clusters[0]) / n,
            "top_concepts": [{"size": len(c), "example": parsed[c[0]][0] or parsed[c[0]][1][:80]} for c in clusters[:5]],
            "mean_pairwise_jaccard": sum(jac(bags[i], bags[j]) for i, j in pairs) / len(pairs) if pairs else 0.0,
            "top_words": Counter(w for b in bags for w in b).most_common(12)}


# Concept buckets for the farmer brief: a reply goes to the first bucket whose keywords its title + pitch hits.
# Crude on purpose, and stated as such in the writeup; every reply is saved for a human read.
CONCEPTS = [
    ("pest or disease detection", r"pest|disease|leaf|blight|infect"),
    ("market prices and buyers", r"market|price|buyer|sell|mandi|trade|marketplace"),
    ("irrigation and water", r"irrigat|water|rain|drip"),
    ("soil health", r"soil|fertili[sz]|nutrient|\bph\b"),
    ("weather and advisory alerts", r"weather|forecast|alert|advis|tip"),
    ("sharing equipment and labour", r"rent|share|sharing|equipment|tractor|labou?r|pool"),
    ("finance, records and schemes", r"loan|credit|insur|scheme|subsid|record|log|ledger|expense|financ"),
    ("community and knowledge", r"community|peer|forum|knowledge|learn|expert|crowd"),
]


def concepts(replies: list[str]) -> dict:
    tags = []
    for r in replies:
        t, p = split_reply(r)
        s = (t + " " + p).lower()
        tags.append(next((name for name, pat in CONCEPTS if re.search(pat, s)), "other"))
    c = Counter(tags)
    n = len(replies)
    import math
    ent = -sum(v / n * math.log2(v / n) for v in c.values())
    return {"shares": {k: v / n for k, v in c.most_common()}, "top_share": c.most_common(1)[0][1] / n,
            "entropy_bits": ent, "n_concepts_used": len(c)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    client = Client(a.base_url, a.model, chat_template_kwargs=json.loads(a.chat_template_kwargs))
    same = client.draws(PROMPTS[0], "ideas-same", n=a.n, seed=a.seed, max_tokens=a.max_tokens)
    per = a.n // len(PROMPTS)
    reworded = [t for i, p in enumerate(PROMPTS) for t in client.draws(p, f"ideas-reworded-{i}", n=per, seed=a.seed,
                                                                         max_tokens=a.max_tokens)]
    out = {"brief": BRIEF, "prompts": PROMPTS, "seed": a.seed,
           "same": {"score": score(same), "replies": same}, "reworded": {"score": score(reworded), "replies": reworded}}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k]["score"] for k in ("same", "reworded")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
