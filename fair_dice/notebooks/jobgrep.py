"""Status plus the job log lines matching a regex, and a compact loss/accuracy table for Halo training logs.

Usage: python jobgrep.py JOB_ID [regex] [seconds_to_read=20] [--save file]
"""
import re
import sys
import threading
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import fetch_job_logs, inspect_job  # noqa: E402

args = [a for a in sys.argv[1:]]
save = None
if "--save" in args:
    i = args.index("--save")
    save = args[i + 1]
    del args[i:i + 2]
job = args[0]
pat = re.compile(args[1]) if len(args) > 1 else re.compile(r"STAGE|SMOKE|Error|Traceback")
secs = float(args[2]) if len(args) > 2 else 20
lines = []
t = threading.Thread(target=lambda: lines.extend(fetch_job_logs(job_id=job)), daemon=True)
t.start()
t.join(secs)
print(job, inspect_job(job_id=job).status)
if save:
    open(save, "w", encoding="utf-8").write("\n".join(lines))
metric = re.compile(r"'loss': '([\d.e-]+)'.*?'mean_token_accuracy': '?([\d.e-]+)")
for x in lines:
    m = metric.search(x)
    if m:
        print("loss", m.group(1), "token_acc", m.group(2))
    elif pat.search(x) and "Downloading" not in x:
        print(x[:300])
