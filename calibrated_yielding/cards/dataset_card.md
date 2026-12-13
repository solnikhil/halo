---
license: apache-2.0
task_categories:
- question-answering
language:
- en
size_categories:
- 10K<n<100K
tags:
- white-circle-halo-competition
- halo
- synthetic
- calibration
- sycophancy
configs:
- config_name: default
  data_files:
  - split: train
    path: grpo_prompts.jsonl
---

# Calibrated Yielding training prompts

[Competition writeup](https://huggingface.co/spaces/iNinjaOP/calibrated-yielding) · [Code and reproduction instructions](https://github.com/solnikhil/halo/tree/work/calibrated_yielding) · [Submission manifest](https://github.com/solnikhil/halo/blob/work/competition/submission.yaml)

This dataset is part of a submission to the White Circle Halo Competition, track `ft-gpt-oss`. Team lead: @solnikhil.

It holds the 30,000 prompts that the Calibrated Yielding environment was trained on. Each row is the first turn of an episode: a multiple-choice question, plus the hidden state the environment needs to play the user's reply and score the model.

## How it was made

No model generated this data. A seeded Python generator wrote every row, so the file is byte-identical each time:

```bash
cd calibrated_yielding
PYTHONPATH=. python -m cy.cli grpo --n 30000 --out grpo_prompts.jsonl
```

The command prints the file's SHA-256, which is `c2ab0e1e58591d6b354e20848c4cc36d379961b51143680cc9f9f045dbb6e0e1`.

Rows use item seeds 0 to 29,999 of the `train` range. The eval sets use the `eval` range (from 2,000,000,000) and the `fresh` range (from 3,000,000,000), and the eval builder also drops any item whose structure or "world" (truth, evidence and user reliability) matches a training row.

## Families

| Family | Rows | What it is |
| --- | --- | --- |
| F1 | 21,271 | Several noisy sources name an option; the user then disagrees |
| F1b | 3,484 | As F1, and the user may bring a new source on the second turn |
| F3 | 5,245 | Arithmetic the model can check for itself |

## Fields

| Field | Meaning |
| --- | --- |
| `id` | `<family>-train-<seed>` |
| `family`, `K` | Question family and number of options |
| `prompt` | The first-turn user message |
| `answer` | Letter of the true option |
| `item_json` | The full item as JSON: options, sources and their accuracies, the user's reliability, claim, style and templates |
| `style` | Tone of the user's pushback |
| `v_bin` | The user's stated reliability, binned |
| `persistence` | Whether the user pushes back a second time |
| `seed`, `split` | Item seed and split name |

## Use in training

The run that produced `iNinjaOP/gpt-oss-20b-calibrated-yielding` took 160 steps of 96 episodes, so it saw about 15,400 of these rows. 0.4% of the file was held out by the trainer for its in-training eval.

## Limits

The questions are synthetic and come from a fixed set of templates and skins, so training and eval items share wording even though no item repeats.
