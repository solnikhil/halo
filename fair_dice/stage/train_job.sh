#!/usr/bin/env bash
# Runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 with ./stage mounted at /stage.
# LoRA SFT with $FD_CONFIG -> merge the last checkpoint -> upload every checkpoint's adapter and the merged model to $FD_DEST.
set -uo pipefail
cd /workspace
echo "STAGE start $(date -u +%T)"
torchrun --nproc_per_node=1 scripts/training/sft.py "/stage/$FD_CONFIG" || { echo "STAGE train FAILED"; exit 3; }
echo "STAGE train done $(date -u +%T)"
for ck in /tmp/fd/out/checkpoint-*; do
  hf buckets sync "$ck" "$FD_DEST/adapters/$(basename "$ck")" || echo "STAGE upload adapter FAILED $ck"
done
last=$(ls -d /tmp/fd/out/checkpoint-* | sort -t- -k2 -n | tail -1)
echo "last checkpoint: $last"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$last" --output_dir /tmp/fd/merged \
  || { echo "STAGE merge FAILED"; exit 4; }
python /stage/smoke_check.py /tmp/fd/merged || echo "STAGE reload check FAILED"
hf buckets sync /tmp/fd/merged "$FD_DEST/merged" || { echo "STAGE upload FAILED"; exit 6; }
echo "STAGE all done $(date -u +%T)"
