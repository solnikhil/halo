"""Copies finished checkpoints from a local output directory to a Hugging Face bucket while a training job runs.

A checkpoint is finished once ``trainer_state.json`` exists and nothing in it has changed for a while. Saving
straight to a mounted bucket left shards under temporary names, so the trainer saves locally and this uploads.

python upload_checkpoints.py --output-dir /tmp/out/run --dest hf://buckets/<user>/<bucket>/run --watch-pid <pid>
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

SETTLE_SECONDS = 90


def is_finished(checkpoint: Path) -> bool:
    if not (checkpoint / "trainer_state.json").exists():
        return False
    newest = max(p.stat().st_mtime for p in checkpoint.rglob("*") if p.is_file())
    return time.time() - newest > SETTLE_SECONDS


def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def sync(source: Path, dest: str) -> bool:
    done = subprocess.run(["hf", "buckets", "sync", str(source), dest, "--exclude", "*.tmp*"])
    return done.returncode == 0


def upload_new(output_dir: Path, dest: str, uploaded: set[str]) -> None:
    for checkpoint in sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        if checkpoint.name in uploaded or not is_finished(checkpoint):
            continue
        if sync(checkpoint, f"{dest}/{checkpoint.name}"):
            uploaded.add(checkpoint.name)
            print(f"uploaded {checkpoint.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--watch-pid", type=int, required=True)
    ap.add_argument("--interval", type=float, default=120)
    a = ap.parse_args()
    output_dir = Path(a.output_dir)
    uploaded: set[str] = set()
    while is_alive(a.watch_pid):
        upload_new(output_dir, a.dest, uploaded)
        time.sleep(a.interval)
    time.sleep(SETTLE_SECONDS + 5)
    upload_new(output_dir, a.dest, uploaded)
    for extra in ("completions", "log"):
        if (output_dir / extra).is_dir():
            sync(output_dir / extra, f"{a.dest}/{extra}")


if __name__ == "__main__":
    main()
