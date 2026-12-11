#!/usr/bin/env bash
# Runs inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 with fair_dice mounted at /fd and the run bucket at /runs.
# Serves the same judge as judge_job.sh and recounts distinct ideas with the sequential partition (fd/eval/judge.py
# partition_seq), writing <file>_seq.json next to each input:
#   1. $FD_SEQ_CHECK files: hackathon sets plus every open_eval prompt set, to compare with the one-call partition;
#   2. $FD_SEQ_FILES files: hackathon sets only.
# Both are space-separated names inside $FD_JUDGE_DIR (the *_judged.json files of judge_job.sh).
set -uo pipefail
cd /fd
export PYTHONPATH=/fd
vllm serve Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --served-model-name fd --port 8000 \
  --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.92 --max-num-seqs 256 > /tmp/vllm.log 2>&1 &
VPID=$!
for i in $(seq 1 360); do
  curl -sf localhost:8000/health > /dev/null && { echo "STAGE judge served after $((i*5))s"; break; }
  kill -0 $VPID 2>/dev/null || { echo "STAGE judge serve FAILED"; tail -60 /tmp/vllm.log; exit 3; }
  sleep 5
done
( while kill -0 $VPID 2>/dev/null; do sleep 60; echo "PROGRESS $(grep -a 'throughput' /tmp/vllm.log | tail -1 | cut -c1-260)"; done ) &
paths() { for f in $1; do echo "$FD_JUDGE_DIR/$f"; done; }
if [[ -n "${FD_SEQ_CHECK:-}" ]]; then
  python3 -m fd.eval.judge --base-url http://localhost:8000/v1 --model fd --seq --seq-suites open_eval --inputs $(paths "$FD_SEQ_CHECK")
  echo "STAGE seq check exit $?"
fi
if [[ -n "${FD_SEQ_FILES:-}" ]]; then
  python3 -m fd.eval.judge --base-url http://localhost:8000/v1 --model fd --seq --inputs $(paths "$FD_SEQ_FILES")
  echo "STAGE seq exit $?"
fi
kill $VPID
echo "STAGE all done"
