---
license: other
license_name: nvidia-nemotron-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
base_model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
library_name: transformers
tags: [halo-competition, white-circle, nemotron, lora, sft, randomness, calibration]
datasets: [iNinjaOP/fair-dice-train, iNinjaOP/fair-dice-eval]
---

# Nemotron 3 Nano 4B, Fair Dice

**Selective Fair Dice**: a post-training entry in the White Circle Halo Competition, track `ft-nemotron`. A LoRA SFT
of [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
(revision `dfaf35de`) trained with Halo 1.3.0, so that the model

- **samples from the distribution you ask for**: "pick a number from 1 to 10", "a coin that lands heads 35% of the
  time", "shuffle these five", "pick the answer letter so each letter is equally likely";
- **answers look-alike questions with one right answer more reliably than the base model** (it still misses 15%
  of draws at temperature 1): "the largest odd number from 693 to 701", "which
  outcome is more likely", "which letter marks the correct answer".

Asked "pick a random number from 1 to 10" 200 times at temperature 1, the base model said 7 in 131 of them.

## Results

Base against trained, five eval seeds (mean [lowest, highest seed]), temperature 1, top_p 1, top_k off, reasoning off.
The matched control is the same recipe with the look-alike twins replaced by as many unrelated exact-answer rows.

| Measure | Base | Trained | Matched control |
| --- | --- | --- | --- |
| Excess TV, all random items (0 = perfect sampler) | 0.287 [0.276, 0.299] | **0.120** [0.115, 0.130] | 0.119 |
| Excess TV, everyday prompts (never trained on) | 0.485 | **0.068** | 0.066 |
| Excess TV, fresh items | 0.261 | **0.143** | 0.138 |
| Single-answer accuracy at T=1 | 0.776 | **0.858** | 0.787 |
| Single-answer items answered more than one way | 0.533 | **0.287** | 0.475 |
| GSM8K full test, greedy | 90.3% | 90.1% | 90.9% |
| MMLU-Pro 1,000 paired, greedy | 50.2% | 50.9% | 51.4% |
| IFEval prompt-level strict | 82.6% | 83.2% | 80.6% |
| Reasoning on: GSM8K / MMLU-Pro / IFEval | 93.0% / 66.0% / 83.9% | 93.0% / 67.0% / 84.1% | 94.0% / 66.7% / 83.4% |
| Tool check, 120 items on unseen tools | 97.5% | 97.5% | 97.5% |

A "be random" system prompt on the base model reaches only 0.258. GSM8K, MMLU-Pro and IFEval
differences are paired on the same items and every 95% interval includes 0.

## Use

Serve with vLLM and pass the sampling values explicitly (the shipped `generation_config.json` sets top_p 0.95, which
cuts low-probability options):

```bash
vllm serve iNinjaOP/nemotron-3-nano-4b-fair-dice --generation-config vllm --mamba-ssm-cache-dtype float32
```

Turn reasoning off with `chat_template_kwargs={"enable_thinking": false}`, as in training. The LoRA adapter alone is
in `adapter/`.

## Training

LoRA r=32, alpha=64 on all 92 linear layers (Mamba `in_proj`/`out_proj`, MLP `up_proj`/`down_proj`, attention
`q/k/v/o_proj`), one epoch over 81,262 rows (`train_v2coin.jsonl`), learning rate 1e-4 cosine, 202 steps of 16 packed 2,048-token
sequences, seed 42, one RTX PRO 6000, about 73 minutes. Config: `fair_dice/stage/sft_nemotron_v2coin.yaml`. Data:
[iNinjaOP/fair-dice-train](https://huggingface.co/datasets/iNinjaOP/fair-dice-train). An earlier version without
the tool rows (it claimed to send emails without calling the tool) is revision `27908890` of this repo.

## Limits

- Coins weighted towards heads get worse; doubling the coin rows did not fix it.
- Shuffles and dice sums, never trained, barely move.
- Picked among three tool-fixed runs on the dev split (all within 0.01 there).
- At temperature 0 every user who sends the same prompt still gets the same answer; the gains need a sampling server.
- Some random answers fall outside the requested set (for a NATO code word it sometimes answers ordinary words).
- No reliable effect on open-ended diversity (100 hackathon ideas for one brief).

Made for the White Circle Halo Competition. Team lead: @solnikhil.
