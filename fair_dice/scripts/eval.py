"""The one eval command: fetch the pinned GSM8K / MMLU-Pro inputs if missing, then score a served model with fd.eval.

    python fair_dice/scripts/eval.py --base-url $VLLM_SERVER_URL --model NAME --seed 0 --out results.json [fd.eval flags]

Serve the model with vLLM and ``--generation-config vllm`` first (fair_dice/README.md). Any other flag goes to
``python -m fd.eval`` (``--help`` lists them).
"""
import argparse
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))

from fd.eval.__main__ import main as eval_main  # noqa: E402
from fd.eval.fetch import main as fetch_main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--suite", default="all")
    parser.add_argument("--data-dir", default="data/public")
    opts, _ = parser.parse_known_args(args)
    if opts.suite in ("all", "regress") and not {"-h", "--help"}.intersection(args):
        fetch_main(["--dest", opts.data_dir])
    raise SystemExit(eval_main(args))
