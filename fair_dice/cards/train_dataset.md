---
license: other
license_name: mixed-see-card
language: [en]
tags: [halo-competition, white-circle, sft, randomness, calibration, synthetic]
pretty_name: Fair Dice training data
size_categories: [10K<n<100K]
---

# Fair Dice training data

Training data for **Selective Fair Dice**, a post-training entry in the White Circle Halo Competition (track
`ft-nemotron`). It was used to LoRA-fine-tune
[nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) with Halo 1.3.0 into
[iNinjaOP/nemotron-3-nano-4b-fair-dice](https://huggingface.co/iNinjaOP/nemotron-3-nano-4b-fair-dice).

The goal: sample from the distribution the user asks for ("pick a random odd number from 693 to 701", "a coin that
lands heads 35% of the time", "pick the correct answer's letter so every letter is equally likely"), and stay exact
on questions worded the same way that have one right answer ("the largest odd number from 693 to 701").

## Files

| File | Rows | What |
| --- | --- | --- |
| `train_main.jsonl` | 74,602 | The set the released model was trained on: 47,680 random-request rows, 23,840 look-alike single-answer rows, 2,762 replay rows |
| `train_ablate.jsonl` | 50,762 | The comparison run: the same without the look-alike rows |
| `train_items.jsonl` | 5,980 | The generated items both sets were built from (item schema in `fair_dice/fd/schema.py`) |
| `replay_gsm8k_base.jsonl` | 2,762 | The base model's own correct greedy answers to GSM8K **train** questions |
| `*.manifest.json` | | Counts per family and kind, build parameters, input and output sha256 |

Each row is `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`, read by Halo SFT with
`conversation_field: messages`, loss on the assistant turn only.

## How it was made

All rows except replay come from seeded Python code, with no model involved
([`fair_dice/fd/gen`](https://github.com/solnikhil/halo/tree/fair-dice/fair_dice/fd/gen), `fd/data`):

- **Random-request rows.** Five families (integer ranges with conditions, weighted coins, user lists with stated or
  verbal weights such as "twice as likely", fixed sets such as planets or months, multiple-choice answer-letter quotas)
  plus a few open categories. Each prompt appears 16 times; the 16 answers are a systematic sample of the stated
  distribution, so each outcome appears ⌊16w⌋ or ⌈16w⌉ times. Answers alternate between a bare answer and a short
  sentence.
- **Look-alike rows.** Every random item has a twin from the same template that asks for one determined answer
  (largest, smallest, alphabetically first, most likely, the correct letter). Each twin appears 8 times.
- **Replay rows.** The base model answered 3,000 GSM8K train questions greedily with reasoning off; the 2,762 graded
  correct were kept as they were written, to keep its maths and its reasoning style. GSM8K test is never used here.

Held out of training entirely, so the eval measures transfer: the everyday prompts (1 to 10, 1 to 100, d6, d20, a
fair coin, a random letter), the dice-sum and shuffle families, every eval template, and the eval parameter ranges.
The contamination check (`python -m fd.checks`) finds no exact, normalised, template or near duplicate (MinHash
Jaccard over word 5-grams with numbers masked; largest eval-to-train similarity 0.18 against a threshold of 0.5).

Rebuild and check the hashes with `python fair_dice/scripts/reproduce.py` (CPU, under a minute).

## Licence

The generated rows are released under Apache-2.0. The replay rows are model outputs of NVIDIA Nemotron 3 Nano 4B
(NVIDIA Nemotron Open Model License) on GSM8K train questions (openai/gsm8k, MIT).

Made for the White Circle Halo Competition. Team lead: @solnikhil.
