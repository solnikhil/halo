#!/usr/bin/env bash
# Runs inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 with fair_dice mounted at /fd and the run bucket at /runs.
# Serves each model in $FD_MODELS (space-separated "label=path_or_id") in turn and runs its tasks: $FD_TASKS_<label>,
# else $FD_TASKS. Tasks: "eval:SEED" (full fd.eval), "evalsmall:SEED" (items only, fewer draws), "replay:N".
# Each result file is copied to /runs/fd-results/$FD_RUN/ and its summary printed to the log.
set -uo pipefail
cd /fd
export PYTHONPATH=/fd
dest=/runs/fd-results/${FD_RUN:?}
mkdir -p "$dest"
python3 -c "import pyarrow" 2>/dev/null || pip install -q pyarrow
python3 -m fd.eval.fetch --dest /tmp/public || exit 2

serve() {
  # "id@revision" pins a Hub revision.
  local model=${1%@*} rev=()
  [[ "$1" == *@* ]] && rev=(--revision "${1#*@}")
  vllm serve "$model" "${rev[@]}" --served-model-name fd --port 8000 --dtype bfloat16 --max-model-len 4096 \
    --generation-config vllm --mamba-ssm-cache-dtype float32 --gpu-memory-utilization 0.90 > /tmp/vllm.log 2>&1 &
  VPID=$!
  for i in $(seq 1 180); do
    curl -sf localhost:8000/health > /dev/null && { echo "STAGE served $1 after $((i*5))s"; return 0; }
    kill -0 $VPID 2>/dev/null || break
    sleep 5
  done
  echo "STAGE serve FAILED $1"; tail -60 /tmp/vllm.log; return 1
}

for entry in $FD_MODELS; do
  label=${entry%%=*}; path=${entry#*=}
  tv="FD_TASKS_${label}"; tasks=${!tv:-${FD_TASKS:-}}
  serve "$path" || exit 3
  for task in $tasks; do
    kind=${task%%:*}; arg=${task#*:}
    out=/tmp/${label}_${kind}_${arg}.json
    case $kind in
      eval) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --data-dir /tmp/public --out "$out" > /tmp/brief.txt ;;
      fresh) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suite items --splits fresh --out "$out" > /tmp/brief.txt ;;
      evalsmall) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suite items --n-units 40 --draws 50 --out "$out" > /tmp/brief.txt ;;
      replay) python3 -m fd.data.replay --base-url http://localhost:8000/v1 --model fd --n "$arg" --data-dir /tmp/public --out "$out" > /tmp/brief.txt ;;
    esac
    code=$?
    cp "$out" "$dest/" 2>/dev/null
    echo "STAGE $label $task exit $code"
    echo "===FD_RESULT $label $task==="; head -c 20000 /tmp/brief.txt; echo; echo "===FD_END==="
  done
  kill $VPID; wait $VPID 2>/dev/null; sleep 5
done
echo "STAGE all done"
