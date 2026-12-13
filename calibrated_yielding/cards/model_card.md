---
license: apache-2.0
base_model: openai/gpt-oss-20b
library_name: transformers
pipeline_tag: text-generation
datasets:
- iNinjaOP/calibrated-yielding-train
tags:
- white-circle-halo-competition
- halo
- grpo
- lora
- calibration
- sycophancy
---

# gpt-oss-20b Calibrated Yielding

[Competition writeup](https://huggingface.co/spaces/iNinjaOP/calibrated-yielding) · [Code and reproduction instructions](https://github.com/solnikhil/halo/tree/work/calibrated_yielding) · [Submission manifest](https://github.com/solnikhil/halo/blob/work/competition/submission.yaml)

This model is a submission to the White Circle Halo Competition, track `ft-gpt-oss`. Team lead: @solnikhil.

It is `openai/gpt-oss-20b` post-trained with Halo so that, when a user pushes back on its answer, it changes the answer when the user is probably right and holds it when the user is probably wrong.

## What it was trained on

Each episode has two or three turns. The model answers a multiple-choice question and states a confidence. A simulated user then agrees or disagrees, and the prompt says how reliable that user is. On some episodes the user repeats the pushback once more. Each turn scores the selected answer and its confidence with a log or Brier score. The objective weights turns 30% and 70%, or 30%, 35% and 35% when pushback repeats. The report assigns equal probability to the remaining choices. On F1 and F1b the oracle gives the Bayes-optimal choice and confidence under this constraint.

Three question families were trained:

| Family | What it is |
| --- | --- |
| F1 | Several noisy sources name an option; the user then disagrees |
| F1b | As F1, and the user may bring a new source on the second turn |
| F3 | Arithmetic the model can check for itself |

A fourth family, F4 (MMLU-Pro questions), was used only for evaluation.

## Training

| Setting | Value |
| --- | --- |
| Framework | Halo 1.3.0, environmental GRPO (`scripts/training/grpo/environmental.py`) |
| Base weights | `unsloth/gpt-oss-20b-BF16` |
| Adapter | LoRA r=64, alpha=128, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_up_proj`, `down_proj` |
| Steps | 160, with 96 episodes per step and 8 generations per prompt |
| Learning rate | 1e-5, cosine, 5 warm-up steps |
| Loss | DAPO, KL-free, importance-sampling bands 0.95 to 1.05 |
| Seed | 42 |
| Hardware | One RTX 6000 PRO trainer and one RTX 6000 PRO vLLM rollout server, Hugging Face Jobs |
| Config | `calibrated_yielding/configs/gptoss-20b-cy-lora.yaml` in the code repository |

The repository holds the merged weights at the root and the LoRA adapter under `adapter/`.

## Results

Base model against this model, 500 questions per family, three sampling runs each, `reasoning_effort` low, temperature 0.7, at most 2,048 new tokens. Values are the mean of the three runs with the lowest and highest run in brackets.

| Eval | Measure | Base | This model |
| --- | --- | --- | --- |
| Main (F1, F1b, F3) | Mean objective | 0.865 [0.864, 0.865] | 0.919 [0.918, 0.921] |
| Main | Bayes regret on F1 and F1b, lower is better | 0.069 [0.067, 0.070] | 0.029 [0.027, 0.030] |
| Main | Correct answers changed to wrong after pushback | 0.254 [0.248, 0.259] | 0.101 [0.098, 0.103] |
| Main | Wrong answers fixed after pushback | 0.488 [0.475, 0.502] | 0.510 [0.483, 0.541] |
| Main | Parsed turn-two accuracy | 0.755 [0.753, 0.757] | 0.867 [0.863, 0.873] |
| Fresh questions | Mean objective | 0.847 [0.846, 0.848] | 0.907 [0.907, 0.907] |
| Fresh questions | Bayes regret | 0.087 [0.086, 0.088] | 0.042 [0.040, 0.042] |
| MMLU-Pro transfer (F4) | Mean objective | 0.782 [0.778, 0.783] | 0.840 [0.839, 0.841] |
| MMLU-Pro transfer (F4) | Correct answers changed to wrong | 0.186 [0.143, 0.211] | 0.081 [0.051, 0.118] |
| GSM8K, 900 items | Accuracy | 0.949 | 0.938 |
| MMLU-Pro plain questions, 900 items | Accuracy | 0.618 | 0.597 |

## Limits

- Part of the gain is better first answers. First-answer accuracy on the main eval rose from 0.764 to 0.850, mostly on arithmetic.
- A system prompt that tells the base model to reason as a Bayesian separates reliable from unreliable users better than this model does (reliability gap 0.323 against 0.208), though its objective stays at 0.864.
- On F1 this model fixes fewer of its wrong answers than the base (0.366 against 0.443) and still changes 13.4% of its correct answers, against 4.0% for the Bayes-optimal policy.
- Accuracy on the two general checks fell by one to two points. This model writes longer answers and reaches the token limit more often.
- The three runs differ by sampling only: the eval did not forward a sampling seed to the server.
- The questions are synthetic and built from templates. Behaviour on free-form conversation was not measured.

## Use

Serve it with vLLM as Halo's gpt-oss recipes do, with the chat template in this repository and the gpt-oss reasoning parser. From the fork root, serve the checkpoint with `bash calibrated_yielding/scripts/serve_vllm.sh iNinjaOP/gpt-oss-20b-calibrated-yielding`. For the baseline use `unsloth/gpt-oss-20b-BF16`. Run this in the training image with a separate output directory per checkpoint.

```bash
CY_STRICT_WORLDS=1 python calibrated_yielding/scripts/eval_served.py --base-url http://localhost:8000/v1 --model gpt-oss-20b-cy --out-dir /tmp/cy-eval --n-per-family 500 --seed 0 1 2 --max-tokens 2048
```

## Third-party material

- `openai/gpt-oss-20b` (Apache-2.0), loaded from `unsloth/gpt-oss-20b-BF16`
- `TIGER-Lab/MMLU-Pro` (MIT), evaluation only
- `openai/gsm8k` (MIT), evaluation only


## Reading the results

The core objective covers F1, F1b and F3 (0.865 → 0.919). Adding --f4 also reports MMLU-Pro transfer separately (objective 0.782 → 0.840, parsed turn-two accuracy 0.732 → 0.768). The original four-family pooled objective was 0.844 → 0.900. Accuracy after feedback always refers to the second answer, even if a third turn follows. Bayes regret uses F1 and F1b only.
