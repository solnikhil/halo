#!/usr/bin/env bash
# Runs inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 with fair_dice mounted at /fd and the run bucket at /runs.
# Serves each model in $FD_MODELS (space-separated "label=path_or_id") in turn and runs its tasks: $FD_TASKS_<label>,
# else $FD_TASKS. Tasks: "eval:SEED" (full fd.eval), "fresh:SEED", "open:SEED" (open-ended sameness: NoveltyBench,
# held-out categories, hackathon), "opendev:SEED" (open-ended dev split), "evalsmall:SEED", "replay:N", and the checks:
# "items:SEED" (Fair Dice eval + canonical splits), "dev:SEED" (Fair Dice dev split), "regress:off" (GSM8K all 1319,
# MMLU-Pro 1000), "regress:on" (300 each, reasoning on), "ifeval:off|on", "tools:off|new|on".
# FD_MAXLEN sets vLLM's --max-model-len (default 4096; reasoning-on checks need 16384).
# Each result file is copied to /runs/fd-results/$FD_RUN/ and its summary printed to the log.
set -uo pipefail
cd /fd
export PYTHONPATH=/fd
dest=/runs/fd-results/${FD_RUN:?}
mkdir -p "$dest"
python3 -m pip install -q pyarrow sentencepiece protobuf 2>/dev/null
python3 -m fd.eval.fetch --dest /tmp/public || exit 2
ON='{"enable_thinking": true}'
IEPY=python3
if env | grep -q '^FD_TASKS.*ifeval'; then
  # IFEval checkers live in lm_eval; install them in a separate venv so vLLM's packages stay as shipped.
  python3 -m venv --system-site-packages /tmp/iev && /tmp/iev/bin/pip install -q "lm_eval[ifeval]" 2>&1 | tail -3
  /tmp/iev/bin/python -c "from lm_eval.tasks.ifeval import utils" && IEPY=/tmp/iev/bin/python
  echo "STAGE ifeval python: $IEPY"
fi

serve() {
  # "id@revision" pins a Hub revision.
  local model=${1%@*} rev=()
  [[ "$1" == *@* ]] && rev=(--revision "${1#*@}")
  vllm serve "$model" "${rev[@]}" --served-model-name fd --port 8000 --dtype bfloat16 --max-model-len "${FD_MAXLEN:-4096}" \
    --generation-config vllm --mamba-ssm-cache-dtype float32 --gpu-memory-utilization 0.85 > /tmp/vllm.log 2>&1 &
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
    name="${kind}_${arg}"
    # file names as in the round-3 results: items:S -> eval_S, tools:new -> tools_off_new
    case $task in
      items:*) name="eval_${arg}" ;;
      tools:new) name="tools_off_new" ;;
    esac
    out=/tmp/${label}_${name}.json
    case $kind in
      eval) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --data-dir /tmp/public --out "$out" > /tmp/brief.txt ;;
      fresh) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suite items --splits fresh --out "$out" > /tmp/brief.txt ;;
      open) python3 -m fd.eval.openended --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suites novelty heldout hackathon --data-dir /tmp/public --out "$out" > /tmp/brief.txt ;;
      opendev) python3 -m fd.eval.openended --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suites dev --data-dir /tmp/public --out "$out" > /tmp/brief.txt ;;
      evalsmall) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suite items --n-units 40 --draws 50 --out "$out" > /tmp/brief.txt ;;
      replay) python3 -m fd.data.replay --base-url http://localhost:8000/v1 --model fd --n "$arg" --data-dir /tmp/public --out "$out" > /tmp/brief.txt ;;
      items) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suite items --out "$out" > /tmp/brief.txt ;;
      dev) python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed "$arg" --suite items --splits dev --out "$out" > /tmp/brief.txt ;;
      regress)
        if [[ $arg == on ]]; then
          python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --suite regress --seed 0 --data-dir /tmp/public --proxy-n 300 --proxy-max-tokens 8192 --chat-template-kwargs "$ON" --out "$out" > /tmp/brief.txt
        else
          python3 -m fd.eval --base-url http://localhost:8000/v1 --model fd --suite regress --seed 0 --data-dir /tmp/public --gsm8k-n 1319 --mmlu-n 1000 --out "$out" > /tmp/brief.txt
        fi ;;
      ifeval)
        if [[ $arg == on ]]; then
          $IEPY -m fd.eval.ifeval --base-url http://localhost:8000/v1 --model fd --data-dir /tmp/public --max-tokens 8192 --chat-template-kwargs "$ON" --out "$out" > /tmp/brief.txt
        else
          $IEPY -m fd.eval.ifeval --base-url http://localhost:8000/v1 --model fd --data-dir /tmp/public --out "$out" > /tmp/brief.txt
        fi ;;
      tools)
        case $arg in
          on) python3 -m fd.eval.tools --base-url http://localhost:8000/v1 --model fd --chat-template-kwargs "$ON" --max-tokens 4096 --out "$out" > /tmp/brief.txt ;;
          new) python3 -m fd.eval.tools --base-url http://localhost:8000/v1 --model fd --n-per-tool 20 --seed 1 --out "$out" > /tmp/brief.txt ;;
          *) python3 -m fd.eval.tools --base-url http://localhost:8000/v1 --model fd --out "$out" > /tmp/brief.txt ;;
        esac ;;
      *) echo "unknown task $task" > /tmp/brief.txt; false ;;
    esac
    code=$?
    cp "$out" "$dest/" 2>/dev/null
    echo "STAGE $label $task exit $code"
    echo "===FD_RESULT $label $task==="; head -c 20000 /tmp/brief.txt; echo; echo "===FD_END==="
  done
  kill $VPID; wait $VPID 2>/dev/null; sleep 5
done
echo "STAGE all done"
