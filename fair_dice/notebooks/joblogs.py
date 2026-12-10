"""Print a job's status and the last lines of its logs without blocking forever.

Usage: python joblogs.py JOB_ID [seconds_to_read=20] [tail=25]
"""
import sys
import threading
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import fetch_job_logs, inspect_job  # noqa: E402

job = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 20
tail = int(sys.argv[3]) if len(sys.argv) > 3 else 25
lines = []


def reader():
    try:
        for line in fetch_job_logs(job_id=job):
            lines.append(line)
    except Exception as e:  # noqa: BLE001
        lines.append(f"[log reader error: {e}]")


t = threading.Thread(target=reader, daemon=True)
t.start()
t.join(secs)
print(job, inspect_job(job_id=job).status)
skip = ("Downloading", "Downloaded", "Prepared", "Installed", "Resolved", " + ")
for line in [x for x in lines if not x.startswith(skip)][-tail:]:
    print(line)
