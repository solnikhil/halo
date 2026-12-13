---
license: other
license_name: nvidia-nemotron-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
base_model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
library_name: transformers
tags: [white-circle-halo-competition, halo-competition, white-circle, nemotron, lora, sft, randomness, calibration, diversity, noveltybench]
datasets: [iNinjaOP/fair-dice-train, iNinjaOP/fair-dice-eval]
---

# Nemotron 3 Nano 4B, Fair Dice

[Competition writeup](https://huggingface.co/spaces/iNinjaOP/fair-dice) · [Code and reproduction instructions](https://github.com/solnikhil/halo/tree/fair-dice/fair_dice) · [Submission manifest](https://github.com/solnikhil/halo/blob/fair-dice/competition/submission.yaml)

**Fair Dice** is a post-training entry in the White Circle Halo Competition, track `ft-nemotron`. It is a LoRA SFT
of [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
(revision `dfaf35de`), trained with Halo 1.3.0. The trained model

- **samples from the distribution you ask for**: "pick a number from 1 to 10", "a coin that lands heads 35% of the
  time", "shuffle these five", "pick the answer letter so each letter is equally likely";
- **gives different people different answers to open-ended requests** (an idea, a name, a joke, a story) instead
  of the same few, while keeping most of the quality;
- **answers look-alike questions that have one right answer more reliably than the base model** (it still misses
  15% of draws at temperature 1): "the largest odd number from 693 to 701", "which letter marks the correct answer".

Across six held-out phrasings of “pick a random number from 1 to 10”, five seeds and 100 draws per phrasing per seed, the share of sevens fell from 59.93% (1,798/3,000) to 10.93% (328/3,000).

On five untrained categories, utility rose from 6.57 to 7.50 while average quality fell from 8.85 to 8.33. Utility rewards distinct ideas and discounts repeats.

## Results: open-ended requests

Each prompt was sent 10 times at temperature 1 (top_p 1, reasoning off). A judge,
[Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) (bf16, greedy, the NoveltyBench v1.1 prompts), sorts the 10
replies into groups that share the same central idea and scores every reply from 1 to 10. **Ideas** is the number of
groups out of 10. **Utility** (NoveltyBench) credits each new idea with its quality and gives repeats nothing, with
later replies weighted less (patience 0.8). Eval seed 0.

| Prompts | Base: ideas / quality / utility | **This model** | Base + "be diverse" system prompt | Base at temperature 1.3 |
| --- | --- | --- | --- | --- |
| NoveltyBench curated, 100 prompts | 6.45 / 8.48 / 6.11 | **8.39 / 7.89 / 6.88** | 9.15 / 7.34 / 6.85 | 6.94 / 5.10 / 3.95 |
| NoveltyBench WildChat sample, 250 real user requests | 5.02 / 7.84 / 4.52 | **6.14 / 7.65 / 5.19** | 8.12 / 6.35 / 5.37 | 4.21 / 3.14 / 1.66 |
| 5 categories never trained, 150 prompts | 6.57 / 8.85 / 6.57 | **8.71 / 8.33 / 7.50** | 9.09 / 7.77 / 7.29 | 8.33 / 5.82 / 5.18 |
| One hackathon brief asked 100 times, in sets of 10 | 6.8 / 8.45 / 6.36 | **7.3 / 7.61 / 6.20** | 7.0 / 6.74 / 5.44 | 9.0 / 5.66 / 5.22 |

The never-trained categories are hackathon ideas, jokes, short-film plots, board game names and college fest
themes. Compared with the base, utility rises by 0.77, 0.67 and 0.93 on the three prompt sets, and every paired 95%
interval is above 0. Compared with the "be diverse" prompt, utility is the same (every interval includes 0) and
quality is higher by 0.56, 1.30 and 0.56 points, without a system prompt. Raising the temperature to 1.3 costs 3.0
to 4.7 quality points and lowers utility. On the single hackathon brief the gain in ideas is small and utility does
not improve.

## Results: random requests, look-alike questions and no-harm checks

Five eval seeds for the items, temperature 1. Checks are greedy and paired on the same items; no difference from the
base is significant at the 5% level (exact McNemar test).

| Measure | Base | Previous release (v2coin) | **This model** |
| --- | --- | --- | --- |
| Excess TV, all random items (0 = perfect sampler) | 0.287 | 0.120 | **0.117** |
| Excess TV, everyday prompts (never trained on) | 0.485 | 0.068 | **0.066** |
| Excess TV, fresh items | 0.261 | 0.143 | **0.150** |
| Single-answer accuracy at T=1 | 0.776 | 0.858 | **0.848** |
| Single-answer items answered more than one way | 0.533 | 0.287 | **0.325** |
| GSM8K full test, reasoning off | 90.3% | 90.1% | **89.6%** |
| MMLU-Pro 1,000, reasoning off | 50.2% | 50.9% | **52.9%** |
| IFEval prompt-level strict, reasoning off | 82.6% | 83.2% | **83.5%** |
| Reasoning on: GSM8K 300 / MMLU-Pro 300 / IFEval | 93.0% / 66.0% / 83.9% | 93.0% / 67.0% / 84.1% | **94.0% / 65.0% / 84.3%** |
| Tool check, 120 items on unseen tools | 97.5% | 97.5% | **97.5%** |

A "be random" system prompt on the base model reaches only 0.258 excess TV.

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
`q/k/v/o_proj`), one epoch over 101,872 rows (`train_v3.jsonl`), learning rate 1e-4 cosine, 246 steps of 16 packed
2,048-token sequences, seed 42, one RTX PRO 6000, about 90 minutes. Config: `fair_dice/stage/sft_nemotron_v3.yaml`.
Data: [iNinjaOP/fair-dice-train](https://huggingface.co/datasets/iNinjaOP/fair-dice-train).

The rows are the previous release's 81,262 (random requests, their look-alike twins, replay and tool-use rows) plus
20,610 open-ended rows. For each of 1,500 open-ended prompts in 38 categories, the base model wrote up to 16 answers
one after another, each time told in a hidden note which answers it had already given and asked for a new idea in
the same format. Qwen3-14B scored every answer from 1 to 10 and answers scoring 6 or more were kept. Each kept answer
is a training row with the plain prompt and without the note, so the model learns to spread its answers to the plain
prompt over many good ideas.

This mix was chosen among three (every kept answer, the first 8 per prompt, only answers scoring 7 or more) on a dev
split of four other categories over three seeds, by utility. Earlier versions of this repo: revision `3eeeae1e`
(round 3, no open-ended rows) and `27908890` (round 1, no tool rows).

## Limits

- Replies lose 0.2 to 0.6 quality points on the three prompt sets and 0.8 to 1.2 on the hackathon brief. Some come
  out odd: strange combinations, forced twists, now and then a stray non-English word.
- Replies are shorter: on NoveltyBench curated the mean falls from 501 to 169 characters.
- On the single hackathon brief, ideas per 10 rise only from 6.8 to 7.3. By a crude keyword count, more of the
  ideas are about soil (52% against 37% for the base).
- Look-alike single-answer questions are answered more than one way a little more often than with the previous
  release: 0.325 against 0.287, paired over 840 items +0.038 [+0.024, +0.054].
- The open-ended numbers rest on one LLM judge. NoveltyBench's older classifier, which undercounts short replies,
  finds fewer distinct replies than the base on NoveltyBench curated (5.53 against 6.35) and more on the other sets.
- Some training categories ask for the same kind of thing as some NoveltyBench curated prompts (names, haiku,
  riddles, gifts), though no text overlaps. On the 82 curated prompts of other kinds, utility still rises by 0.69
  [+0.26, +1.13].
- Coins weighted towards heads get worse than the base. Shuffles and dice sums, never trained, barely move.
- At temperature 0 every user who sends the same prompt still gets the same answer; the gains need sampling.
- One training run per mix. The open-ended held-out results are from one eval seed; the dev split has three.
- The base model's replies were sampled on H100 GPUs and this model's on an RTX PRO 6000, with the same harness,
  seeds and items; one judge job scored both.

Made for the White Circle Halo Competition. Team lead: @solnikhil.
