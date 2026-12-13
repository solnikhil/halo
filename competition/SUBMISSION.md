# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @solnikhil
- Branch of the public fork that holds the final code: work

## What changed and why

Calibrated Yielding is a Halo environment, in `calibrated_yielding/`, for one behaviour: after a user pushes back, the model should change its answer when the user is probably right and hold it when the user is probably wrong. The model answers a multiple-choice question with a confidence, a simulated user of stated reliability agrees or disagrees, and the objective combines log or Brier scores across turns (30/70 or 30/35/35 for repeated pushback). gpt-oss-20b was trained on it with Halo's environmental GRPO and a LoRA adapter for 160 steps, through `calibrated_yielding/scripts/train_grpo.py` and `configs/gptoss-20b-cy-lora.yaml`. No file under `halo/` is changed. The eval is `calibrated_yielding/scripts/eval_served.py`, which runs Halo's stock `eval_env.py` on held-out items.

## Result

Mean objective on the main eval (families F1, F1b, F3), a score from 0 to 1: **0.865 for the base model, 0.919 for the trained one**. Conditions: 500 items per family, 3 sampling runs per model, temperature 0.7, `reasoning_effort` low, at most 2048 new tokens, vLLM 0.32.0 on one RTX 6000 PRO, training seed 42. Each number is the mean of the 3 runs.

| Point | Base | Trained |
| --- | --- | --- |
| Main, Bayes regret (lower is better) | 0.069 | 0.029 |
| Main, correct answers changed to wrong (lower is better) | 0.254 | 0.101 |
| Main, wrong answers fixed | 0.488 | 0.51 |
| Main, reliability gap | 0.184 | 0.208 |
| Main, first-answer accuracy | 0.764 | 0.85 |
| Main, parsed turn-two accuracy | 0.755 | 0.867 |
| Main F1, wrong answers fixed | 0.443 | 0.366 |
| Fresh items, mean objective | 0.847 | 0.907 |
| Fresh items, Bayes regret | 0.087 | 0.042 |
| MMLU-Pro transfer (F4), mean objective | 0.782 | 0.84 |
| MMLU-Pro transfer (F4), parsed turn-two accuracy | 0.732 | 0.768 |
| MMLU-Pro transfer (F4), correct answers changed to wrong | 0.186 | 0.081 |
| Regression check, GSM8K accuracy | 0.949 | 0.938 |
| Regression check, plain MMLU-Pro accuracy | 0.618 | 0.597 |

The core objective covers F1, F1b and F3 (0.865 → 0.919). Adding --f4 also reports MMLU-Pro transfer separately (objective 0.782 → 0.840, parsed turn-two accuracy 0.732 → 0.768). The original four-family pooled objective was 0.844 → 0.900. Accuracy after feedback always refers to the second answer, even if a third turn follows. Bayes regret uses F1 and F1b only.

On 2,013 post hoc pairs with identical first answers and claims, pushback and no format failures, flips fell from 24.97% to 9.82% and repairs fell from 46.83% to 45.18%. Match by repeat and item ID with `python calibrated_yielding/scripts/matched.py --root /tmp/cy-data` after downloading the eval dataset there. These are repeated questions with unpaired sampling.

The base model with a Bayes system prompt scores 0.864 on the main objective and 0.323 on the reliability gap. The manifest lists every measured point.

## How to reproduce

```bash
python calibrated_yielding/scripts/reproduce.py
```

It needs no GPU and takes about 3 minutes: it rebuilds the training prompts and checks their hash, rebuilds the eval sets, checks train and eval for overlap, and prints the reported numbers. To score a model, serve it with `bash calibrated_yielding/scripts/serve_vllm.sh unsloth/gpt-oss-20b-BF16` in Halo's vLLM image on one GPU, then run `finetune.eval_command` from the manifest. Repeat with `iNinjaOP/gpt-oss-20b-calibrated-yielding` and a new output directory. The results were measured on RTX 6000 PRO.

## What it builds on

Nothing from another participant.

Third-party versions. Unpinned hashes identify the Hub main revisions at run time by commit history, not verified local snapshots.

- `openai/gpt-oss-20b` (Apache-2.0): `6cee5e81ee83917806bbde320786a8fb61efebee`. Upstream model and early baseline; unpinned.
- `unsloth/gpt-oss-20b-BF16` (Apache-2.0): `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`. BF16 training base; unpinned.
- `TIGER-Lab/MMLU-Pro` (MIT): `b189ec765aa7ed75c8acfea42df31fdae71f97be`. Transfer and regression evaluation.
- `openai/gsm8k` (MIT): `740312add88f781978c0658806c59bc2815b9866`. Regression evaluation.

## Limits

- Part of the gain is better first answers, mostly on arithmetic.
- The trained model holds correct answers far more often, but tells reliable users from unreliable ones only slightly better than the base; a Bayes system prompt does better on that one measure.
- On F1 it fixes fewer of its wrong answers than the base.
- GSM8K and plain MMLU-Pro accuracy fall by one to two points.
- The 3 runs per model differ by sampling only, and there was one training run.
- All items are synthetic and templated. Free-form conversation was not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @solnikhil, 2026-12-08
