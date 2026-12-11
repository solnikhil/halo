"""Steps, runtime and final loss from a model repo's adapter/trainer_state.json.

Usage: python trainer_info.py REPO [REVISION]
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import hf_hub_download  # noqa: E402

repo = sys.argv[1]
rev = sys.argv[2] if len(sys.argv) > 2 else None
s = json.load(open(hf_hub_download(repo, "adapter/trainer_state.json", revision=rev), encoding="utf-8"))
logs = s["log_history"]
losses = [x for x in logs if "loss" in x]
end = [x for x in logs if "train_runtime" in x]
print(repo, "global_step", s.get("global_step"), "epochs", s.get("epoch"))
print("first loss", losses[0].get("loss"), "last loss", losses[-1].get("loss"),
      "last token acc", losses[-1].get("mean_token_accuracy"))
if end:
    print("train_runtime_s", end[-1]["train_runtime"], "train_loss", end[-1].get("train_loss"))
