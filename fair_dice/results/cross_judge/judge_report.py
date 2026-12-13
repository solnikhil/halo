import argparse
import json
from pathlib import Path

import numpy as np

from judges import providers, records


def metrics(quality, groups):
    assert len(quality) == len(groups) == 10
    weights = [0.8 ** i for i in range(10)]
    utility = sum(w*q for i, (w, q) in enumerate(zip(weights, quality)) if groups[i] not in groups[:i])
    return [len(set(groups)), sum(quality)/10, utility/sum(weights)]


def analyze(root, scores):
    original = records(root)
    external = {}
    usage = {}
    for api in providers:
        rows = [json.loads(line) for line in (scores / f"{api}.jsonl").read_text().splitlines()]
        valid = [r for r in rows if "groups" in r]
        assert len(valid) == 501 and all(r["model"] == providers[api][1] for r in valid)
        indexed = {(r["id"], r["arm"]): r for r in valid if r["id"] != "control"}
        assert set(indexed) == {(k, m) for k in original for m in ("base", "v3")}
        external[api] = indexed
        usage[api] = {"calls": len(rows), "usd": sum(r["usd"] for r in rows),
                      "tokens": [sum(r.get("tokens", [0, 0])[i] for r in rows) for i in range(2)]}
    suites = {}
    for suite in ("novelty_curated", "open_eval"):
        ids = sorted(k for k, pair in original.items() if pair["base"]["suite"] == suite)
        rng = np.random.default_rng(140126)
        ix = rng.integers(len(ids), size=(10000, len(ids)))
        deltas = {}
        results = {}
        for judge in ("qwen", *providers):
            def point(k, model):
                if judge == "qwen":
                    row = original[k][model]
                    m = metrics(row["quality"], row["partition_llm"])
                    assert abs(m[2] - row["utility_llm"]) < 1e-8
                    return m
                row = external[judge][k, model]
                return metrics(row["quality"], row["groups"])

            base, trained = [np.array([point(k, model) for k in ids]) for model in ("base", "v3")]
            diff = trained-base
            deltas[judge] = diff[:, 2]
            low, high = np.percentile(diff[ix].mean(axis=1), [2.5, 97.5], axis=0)
            results[judge] = {name: dict(base=float(base[:, i].mean()), trained=float(trained[:, i].mean()),
                                         delta=float(diff[:, i].mean()), low=float(low[i]), high=float(high[i]))
                              for i, name in enumerate(("distinct", "quality", "utility"))}
        signs = np.sign(np.round(list(deltas.values()), 9))
        suites[suite] = {"n": len(ids), "all_signs_match": int((signs == signs[0]).all(axis=0).sum()),
                         "qwen_fallback_pairs":sum(any(not r["partition_llm_valid"] for r in original[k].values()) for k in ids),
                         "results": results}
    return {"usage": usage, "suites": suites}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="fair_dice/results/r4judge on the fair-dice branch")
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, Path(__file__).resolve().parent), indent=2))
