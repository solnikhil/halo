#!/usr/bin/env bash
# Serves a gpt-oss-20b model for the Calibrated Yielding eval, with the settings the reported results used.
# Run inside Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) from the root of the checkout:
#   bash calibrated_yielding/scripts/serve_vllm.sh unsloth/gpt-oss-20b-BF16                    # base model
#   bash calibrated_yielding/scripts/serve_vllm.sh iNinjaOP/gpt-oss-20b-calibrated-yielding    # trained model
# Then score it from Halo's training image with scripts/eval_served.py --model gpt-oss-20b-cy.
set -euo pipefail

model=${1:?model id or path}
template=${CY_CHAT_TEMPLATE:-jinja-templates/gpt-oss/gpt-oss-harmony.jinja}

exec vllm serve "$model" --served-model-name gpt-oss-20b-cy --port "${PORT:-8000}" --dtype auto \
  --gpu-memory-utilization 0.90 --max-model-len 8192 --enable-prefix-caching --moe-backend triton \
  --return-tokens-as-token-ids --chat-template "$template" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
