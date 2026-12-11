"""Run the diversity measures on the saved round-3 hackathon replies (100 per seed, one brief) for base and v2coin."""
import json
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))
from fd.eval.diversity import SELECT_EMBED, embed, score_replies  # noqa: E402
from fd.eval.ideas import split_reply  # noqa: E402

R = FD / "results" / "r3"
for m in ("base", "v2coin"):
    for cond in ("same",):
        d = json.load(open(R / f"{m}_ideas_0.json", encoding="utf-8"))
        replies = d[cond]["replies"]
        texts = [" ".join(split_reply(r)) for r in replies]
        s = score_replies(texts)
        E = embed(texts, SELECT_EMBED)
        S = E @ E.T
        clus = {}
        for tau in (0.6, 0.7, 0.75, 0.8, 0.85):
            heads = []
            for i in range(len(texts)):
                if not any(S[i, h] >= tau for h in heads):
                    heads.append(i)
            clus[tau] = len(heads)
        print(m, cond, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "partition"},
              "miniLM clusters by tau", clus)
