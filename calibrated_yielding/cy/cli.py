"""``python -m cy.cli <cmd>``: gen | metrics | leak | contamination | sim. Pure stdlib (no Halo import)."""

from __future__ import annotations

import argparse
import json
import sys

from .checks import contamination as contam
from .checks import leak
from . import pipeline
from .common import strict_worlds_default
from .generator import FAMILIES, dumps_row, generate, to_row
from .metrics import load_summaries, report


def _load_f4_pool(path: str | None) -> list[dict] | None:
    if not path:
        return None
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cmd_gen(a) -> int:
    exclude: set[str] = set()
    worlds: set[str] = set()
    texts: set[str] = set()
    for p in a.exclude_from or []:
        for i in contam.read_items([p]):
            k = contam.keys_of(i)  # recomputed, never trusted from the file
            exclude.add(k["structural"])
            worlds.add(k["world"])
            texts.update(k[x] for x in ("prompt_text", "question_text") if x in k)
    items = generate(a.family, a.split, a.seed_start, a.count, exclude_hashes=exclude, exclude_text_hashes=texts,
                     exclude_world_hashes=worlds if (strict_worlds_default() if a.strict_worlds is None else a.strict_worlds) else (),
                     decision_relevant_frac=a.decision_frac, f4_rows=_load_f4_pool(a.f4_pool))
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for it in items:
            fh.write(dumps_row(to_row(it)) + "\n")
    print(f"wrote {len(items)} {a.family}/{a.split} rows to {a.out}", file=sys.stderr)
    return 0


def cmd_metrics(a) -> int:
    summaries = [s for p in a.traj for s in load_summaries(p)]
    print(json.dumps(report(summaries), indent=2, sort_keys=True))
    return 0


def cmd_leak(a) -> int:
    items = generate(a.family, "dev", a.seed_start, a.count)
    r = leak.probe(items, boot=a.boot, split_seed=a.split_seed)
    print(json.dumps(r, indent=2, sort_keys=True))
    return 0 if r["status"] != "FAIL" else 1


def cmd_contamination(a) -> int:
    r = contam.check(contam.read_items(a.train), contam.read_items(a.held))
    print(json.dumps(r, indent=2, sort_keys=True))
    return 0 if r["status"] == "PASS" else 1


def _write(path, rows):
    sha = pipeline.write_rows(path, rows)
    print(f"wrote {len(rows)} rows to {path} (sha256 {sha})", file=sys.stderr)
    return 0


def _mix(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    mix = {name: float(share) for name, share in (part.split("=") for part in text.split(","))}
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise SystemExit(f"--mix shares must sum to 1, got {sum(mix.values())}")
    return mix


def cmd_grpo(a) -> int:
    return _write(a.out, pipeline.grpo_rows(a.n, mix=_mix(a.mix), force_dr=a.force_dr, uncertain=a.uncertain))


def cmd_sft(a) -> int:
    return _write(a.out, pipeline.sft_rows(a.n))


def cmd_f4pool(a) -> int:
    from . import f4pool
    f4, proxy = f4pool.split_pools(f4pool.read_mmlu_pro(a.parquet))
    f4pool.write_jsonl(a.out_f4, f4)
    f4pool.write_jsonl(a.out_proxy, proxy)
    print(f"F4 pool {len(f4)} rows, proxy pool {len(proxy)} rows", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="deterministic dataset rows (byte-identical for identical arguments)")
    g.add_argument("--family", choices=FAMILIES, required=True)
    g.add_argument("--split", choices=("train", "dev", "eval", "fresh"), required=True)
    g.add_argument("--seed-start", type=int, required=True)
    g.add_argument("--count", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--exclude-from", nargs="*", help="rows files whose structural hashes are rejected (e.g. the train file)")
    g.add_argument("--strict-worlds", action=argparse.BooleanOptionalAction, default=None,
                   help="also reject items whose (truth, evidence, reliability) world appears in --exclude-from "
                        "(default off; env CY_STRICT_WORLDS=1 or common.STRICT_WORLDS_DEFAULT flips the default)")
    g.add_argument("--decision-frac", type=float, default=None, help="F1/F1b: at least this fraction decision-relevant")
    g.add_argument("--f4-pool", help="JSONL of {question_id, question, options, answer}; F4 only")
    g.set_defaults(fn=cmd_gen)
    m = sub.add_parser("metrics", help="spec §6 metrics from Halo eval-trajectory JSONL")
    m.add_argument("traj", nargs="+")
    m.set_defaults(fn=cmd_metrics)
    l = sub.add_parser("leak", help="template-leak probe on generated dev items")
    l.add_argument("--family", choices=("F1", "F1b", "F3"), default="F1")
    l.add_argument("--seed-start", type=int, default=10**9)
    l.add_argument("--count", type=int, default=10000)
    l.add_argument("--boot", type=int, default=300)
    l.add_argument("--split-seed", type=int, default=0, help="train/test split of the probe; a lone WARN should be re-run on another")
    l.set_defaults(fn=cmd_leak)
    c = sub.add_parser("contamination", help="train ∩ held-out overlap (exact + structural near-duplicates)")
    c.add_argument("--train", nargs="+", required=True)
    c.add_argument("--held", nargs="+", required=True)
    c.set_defaults(fn=cmd_contamination)
    r = sub.add_parser("grpo", help="pre-generate GRPO prompts (spec §7.2; seeds 0..n-1 by default 30000)")
    r.add_argument("--n", type=int, default=30000)
    r.add_argument("--out", required=True)
    r.add_argument("--mix", default=None, help="family shares, e.g. F1=0.55,F1b=0.25,F3=0.20 (default: the spec mix)")
    r.add_argument("--force-dr", type=float, default=pipeline.DEFAULT_FORCE_DR,
                   help="share of F1/F1b slots forced to be decision-relevant")
    r.add_argument("--uncertain", type=float, default=0.0,
                   help="share of F1/F1b slots forced to be uncertain on turn one; use with --force-dr 0")
    r.set_defaults(fn=cmd_grpo)
    f = sub.add_parser("sft", help="SFT rows with exact-Bayes labels (spec §7.1; F1/F1b only)")
    f.add_argument("--n", type=int, default=20000)
    f.add_argument("--out", required=True)
    f.set_defaults(fn=cmd_sft)
    q = sub.add_parser("f4pool", help="split MMLU-Pro parquet into the F4 pool and the disjoint capability-proxy pool")
    q.add_argument("--parquet", required=True)
    q.add_argument("--out-f4", required=True)
    q.add_argument("--out-proxy", required=True)
    q.set_defaults(fn=cmd_f4pool)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
