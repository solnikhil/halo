"""Side by side replies of several open-ended result files for the same prompts.

    python fair_dice/scripts/open_peek.py SUITE N_PROMPTS N_REPLIES FILE [FILE ...]
Prints, for the first N_PROMPTS prompts of SUITE (matched on prompt id), the first N_REPLIES replies of each file,
one line each, cut to 150 characters.
"""
import json
import sys

suite, n_p, n_r = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
docs = [(p, json.load(open(p, encoding="utf-8"))) for p in sys.argv[4:]]
by = [{r["id"]: r for r in d["per_prompt"] if r["suite"] == suite} for _, d in docs]
ids = [i for i in by[0] if all(i in b for b in by)][:n_p]
for i in ids:
    print("=" * 100)
    print("PROMPT:", by[0][i]["prompt"][:300].replace("\n", " "))
    for (p, _), b in zip(docs, by):
        r = b[i]
        q = r.get("quality")
        print(f"  -- {p.split(chr(92))[-1].split('/')[-1]}  distinct_llm={r.get('distinct_llm')}  q={q}")
        for x in r["replies"][:n_r]:
            print("     *", " ".join(x.split())[:150])
