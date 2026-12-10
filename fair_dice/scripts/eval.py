"""The one eval command: fetch the pinned GSM8K / MMLU-Pro inputs if missing, then score a served model with fd.eval.

    python fair_dice/scripts/eval.py --base-url $VLLM_SERVER_URL --model NAME --seed 0 --out results.json [fd.eval flags]

Serve the model with vLLM and ``--generation-config vllm`` first (fair_dice/README.md). Any other flag goes to
``python -m fd.eval`` (``--help`` lists them).
"""
import sys
from pathlib import Path

FD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FD))

from fd.eval.__main__ import main as eval_main  # noqa: E402
from fd.eval.fetch import main as fetch_main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    data = args[args.index("--data-dir") + 1] if "--data-dir" in args else "data/public"
    fetch_main(["--dest", data])
    if "--data-dir" not in args:
        args += ["--data-dir", data]
    raise SystemExit(eval_main(args))
