#!/usr/bin/env bash
# Runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 with ./stage mounted at /stage.
# 20-step LoRA SFT -> merge -> reload and sample -> upload adapter and merged model to the bucket at $FD_DEST.
set -uo pipefail
cd /workspace
echo "STAGE start $(date -u +%T)"
nvidia-smi --query-gpu=name,memory.total --format=csv
torchrun --nproc_per_node=1 scripts/training/sft.py /stage/sft_nemotron_smoke.yaml || { echo "STAGE train FAILED"; exit 3; }
echo "STAGE train done $(date -u +%T)"
adapter=$(dirname "$(find /tmp/fd/out -name adapter_model.safetensors | sort | tail -1)")
echo "adapter dir: $adapter"; ls -la "$adapter"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$adapter" --output_dir /tmp/fd/merged \
  || { echo "STAGE merge FAILED"; exit 4; }
echo "STAGE merge done $(date -u +%T)"; ls -la /tmp/fd/merged
python /stage/smoke_check.py /tmp/fd/merged || { echo "STAGE reload FAILED"; exit 5; }
echo "STAGE reload done $(date -u +%T)"
hf buckets sync "$adapter" "$FD_DEST/adapter" && hf buckets sync /tmp/fd/merged "$FD_DEST/merged" \
  || { echo "STAGE upload FAILED"; exit 6; }
echo "STAGE all done $(date -u +%T)"
