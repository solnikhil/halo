"""Gzip the round-4 open-ended targets (base-model answers with Qwen3-14B scores) into results/r4data so the CPU
reproduce script can rebuild train_v3*.jsonl without the Hub. mtime=0 keeps the archives byte-stable."""
import gzip
import hashlib
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
out = FD / "results" / "r4data"
out.mkdir(parents=True, exist_ok=True)
for name in ("open_targets_scored_a.jsonl", "open_targets_scored_b.jsonl"):
    raw = (FD / "stage" / name).read_bytes()
    with open(out / (name + ".gz"), "wb") as fh, gzip.GzipFile(filename=name, mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(raw)
    print(name, len(raw), "->", (out / (name + ".gz")).stat().st_size, "sha256", hashlib.sha256(raw).hexdigest())
