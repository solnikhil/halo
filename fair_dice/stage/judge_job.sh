#!/usr/bin/env bash
# Runs inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 with fair_dice mounted at /fd and the run bucket at /runs.
# Serves the judge (Qwen/Qwen3-32B, bf16) and scores open-ended result files in $FD_JUDGE_DIR with fd/eval/judge.py
# (NoveltyBench v1.1 grouping and quality prompts). Writes <file>_judged.json next to each input.
# FD_JUDGE_FILES (optional): space-separated file names inside $FD_JUDGE_DIR, judged in that order. Default: every
# *.json there that is not already a _judged file, in name order.
# FD_JUDGE_ARGS (optional): extra fd.eval.judge flags, e.g. "--chunks" to score the hackathon sets in sets of 10
# (inputs are then the *_judged.json files).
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
# progress: vLLM's own throughput line, once a minute
( while kill -0 $VPID 2>/dev/null; do sleep 60; echo "PROGRESS $(grep -a 'throughput' /tmp/vllm.log | tail -1 | cut -c1-260)"; done ) &
if [[ -n "${FD_JUDGE_FILES:-}" ]]; then
  files=$(for f in $FD_JUDGE_FILES; do echo "$FD_JUDGE_DIR/$f"; done)
else
  files=$(ls "$FD_JUDGE_DIR"/*.json | grep -v _judged)
fi
python3 -m fd.eval.judge --base-url http://localhost:8000/v1 --model fd ${FD_JUDGE_ARGS:-} --inputs $files
echo "STAGE judge exit $?"
kill $VPID
echo "STAGE all done"
