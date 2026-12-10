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

Base against trained, three eval seeds each (mean [lowest, highest seed]); the comparison run is the same recipe
without the look-alike rows. Temperature 1, top_p 1, top_k off, reasoning off.

| Measure | Base | Trained | Without look-alikes |
| --- | --- | --- | --- |
| Excess TV, all random items (0 = perfect sampler) | 0.287 [0.276, 0.301] | **0.147** [0.138, 0.152] | 0.150 [0.143, 0.161] |
| Excess TV, everyday prompts (never trained on) | 0.494 [0.491, 0.498] | **0.074** [0.066, 0.086] | 0.093 [0.079, 0.111] |
| Excess TV, new templates, ranges and two unseen families | 0.258 [0.250, 0.264] | **0.172** [0.161, 0.180] | 0.175 [0.165, 0.182] |
| Single-answer accuracy at T=1 | 0.785 [0.780, 0.789] | **0.847** [0.833, 0.869] | 0.700 [0.686, 0.717] |
| Single-answer items answered more than one way | 0.510 [0.476, 0.565] | **0.308** [0.268, 0.327] | 0.665 [0.631, 0.690] |
| GSM8K, 300 items, greedy | 0.926 [0.917, 0.940] | 0.927 [0.920, 0.937] | 0.924 [0.920, 0.927] |
| MMLU-Pro, 300 items, greedy | 0.493 [0.463, 0.547] | 0.477 [0.443, 0.527] | 0.512 [0.473, 0.563] |
| IFEval, 541 prompts, prompt-level strict | 0.826 | 0.821 | not run |

Training on random requests alone (the comparison run) makes the model sample fairly but answer single-answer
questions less consistently; its GSM8K and MMLU-Pro do not drop. The look-alike rows keep the sampling gain and
fix that confusion. Most of the gain is on integer ranges; shuffles barely move (0.263 to 0.241) and held-out coin
probabilities get slightly worse (0.077 to 0.095). On the 36 everyday single-answer twins the share answered more
than one way rises (0.11 to 0.17). Some random answers fall outside the requested set (for a NATO code word it
often answers words such as "bear").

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
`q/k/v/o_proj`), one epoch over 74,602 rows, learning rate 1e-4 cosine, 152 steps of 16 packed 2,048-token sequences,
one RTX PRO 6000, 62 minutes. Config: `fair_dice/stage/sft_nemotron_main.yaml`. Data:
[iNinjaOP/fair-dice-train](https://huggingface.co/datasets/iNinjaOP/fair-dice-train).

## Limits

- One training run per recipe; the three seeds vary the eval items and sampling, not training.
- MMLU-Pro is 1 to 2 points lower on every seed (paired, same items); within the noise of 300 items but consistent.
- No tool-use check.
- At temperature 0 every user who sends the same prompt still gets the same answer; the gains need a sampling server.
- On open-ended prompts (100 hackathon ideas for one brief) the base model already varies its titles; training
  spread the themes a little (see the eval dataset), but it was not trained for open-ended diversity.

Made for the White Circle Halo Competition. Team lead: @solnikhil.
