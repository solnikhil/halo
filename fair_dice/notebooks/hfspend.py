"""Sum HF Jobs spend from job durations and the flavor price list.

Usage: python hfspend.py [since_iso=2026-12-11T00:00:00]
Prints one line per job (created, flavor, stage, minutes, dollars) and the total. Running jobs count the minutes so far.
"""
import sys
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi  # noqa: E402

PER_HOUR = {"cpu-basic": 0.01, "cpu-upgrade": 0.03, "rtx-pro-6000": 2.75, "rtx-pro-6000x2": 5.50,
            "a100-large": 2.50, "h200": 5.00, "l4x1": 0.80, "l40sx1": 1.80, "a10g-small": 1.00, "a10g-large": 1.50,
            "t4-small": 0.40, "t4-medium": 0.60, "cpu-xl": 1.00, "cpu-performance": 1.90}

since = datetime.fromisoformat(sys.argv[1] if len(sys.argv) > 1 else "2026-12-11T00:00:00").replace(tzinfo=timezone.utc)
api = HfApi()
total = 0.0
rows = []
for j in api.list_jobs():
    created = j.created_at if j.created_at.tzinfo else j.created_at.replace(tzinfo=timezone.utc)
    if created < since:
        continue
    flavor = str(j.flavor)
    stage = str(j.status.stage)
    secs = 0
    try:
        info = api.inspect_job(job_id=j.id)
        d = getattr(info, "durations", None)
        if d is not None:
            secs = (d.get("running_secs") if isinstance(d, dict) else getattr(d, "running_secs", 0)) or 0
    except Exception:  # noqa: BLE001
        pass
    if not secs and j.status.stage in ("COMPLETED", "ERROR", "CANCELED") and getattr(j, "started_at", None):
        secs = 0
    cost = secs / 3600 * PER_HOUR.get(flavor, 0.0)
    total += cost
    rows.append((created.strftime("%m-%d %H:%M"), flavor, stage, secs / 60, cost, getattr(j, "labels", {}) or {}, j.id))
for r in sorted(rows, key=lambda r: (r[0], r[6])):
    print(f"{r[0]}  {r[1]:<14} {r[2]:<10} {r[3]:6.1f} min  ${r[4]:5.2f}  {r[5].get('name', '')}  {r[6]}")
print(f"TOTAL ${total:.2f} over {len(rows)} jobs since {since.isoformat()}"
      " (cancelled jobs report no running time: add them by hand)")
