#!/usr/bin/env bash
# Launches the Calibrated Yielding GRPO run on Hugging Face Jobs: one vLLM rollout server and one trainer, in a
# network group. Both jobs carry a hard timeout, and the trainer cancels the server when it ends.
#   bash calibrated_yielding/scripts/launch_hf_training.sh <run-name> <config.yaml> [timeout, default 12h]
# CY_GRPO_ARGS adds arguments to `cy.cli grpo`, e.g. "--mix F1=0.55,F1b=0.25,F3=0.20 --force-dr 0 --uncertain 0.5".
# Run from the root of the Halo checkout. Needs `hf auth login` and a private bucket (HF_BUCKET, default halo-runs).
set -euo pipefail

run=${1:?run name}
config=${2:?config path under calibrated_yielding/configs}
limit=${3:-12h}
flavor=${HF_FLAVOR:-rtx-pro-6000}
bucket=${HF_BUCKET:-halo-runs}
grpo_args=${CY_GRPO_ARGS:-}
user=$(hf auth whoami --format json | python -c "import json,sys; print(json.load(sys.stdin)['user'])")
dest="hf://buckets/$user/$bucket/$run"
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'

server=$(hf jobs run --detach --name "$run-vllm" --flavor "$flavor" --timeout "$limit" \
  --network-group "$run" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN \
  -v ./jinja-templates:/jinja-templates:ro \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  vllm serve unsloth/gpt-oss-20b-BF16 --port 8000 --dtype auto --gpu-memory-utilization 0.85 \
  --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton --enable-return-routed-experts \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
  --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  | python -c "import re,sys; print(re.findall(r'\bid\W+([0-9a-f]{24})', sys.stdin.read())[-1])")
echo "server job $server"

trainer=$(hf jobs run --detach --name "$run-trainer" --flavor "$flavor" --timeout "$limit" \
  --network-group "$run" --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -e CY_SERVER_JOB="$user/$server" -e CY_DEST="$dest" -e CY_CONFIG="/cy/configs/$(basename "$config")" \
  -e CY_GRPO_ARGS="$grpo_args" \
  -v ./calibrated_yielding:/cy:ro \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0 -- \
  bash -lc 'set -uo pipefail
    trap "hf jobs cancel \"$CY_SERVER_JOB\" || true" EXIT
    export PYTHONPATH=/cy:/workspace
    hf buckets sync --help > /dev/null || exit 2
    out=$(sed -n "s/^output_dir: *//p" "$CY_CONFIG")
    mkdir -p /tmp/cy "$out"
    python -m cy.cli grpo --n 30000 $CY_GRPO_ARGS --out /tmp/cy/grpo_prompts.jsonl || exit 3
    cd /workspace
    torchrun --nproc_per_node=1 /cy/scripts/train_grpo.py "$CY_CONFIG" \
      --rollout_server_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" &
    train=$!
    python /cy/scripts/upload_checkpoints.py --output-dir "$out" --dest "$CY_DEST" --watch-pid "$train" &
    upload=$!
    wait "$train"; code=$?
    wait "$upload"
    exit "$code"' \
  | python -c "import re,sys; print(re.findall(r'\bid\W+([0-9a-f]{24})', sys.stdin.read())[-1])")
echo "trainer job $trainer"
echo "logs: hf jobs logs -f $user/$trainer"
echo "checkpoints: $dest"
