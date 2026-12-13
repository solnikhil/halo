---
license: apache-2.0
language:
- en
tags:
- white-circle-halo-competition
- halo
- synthetic
- calibration
- sycophancy
---

# Calibrated Yielding eval items and trajectories

[Competition writeup](https://huggingface.co/spaces/iNinjaOP/calibrated-yielding) · [Code and reproduction instructions](https://github.com/solnikhil/halo/tree/work/calibrated_yielding) · [Submission manifest](https://github.com/solnikhil/halo/blob/work/competition/submission.yaml)

This dataset is part of a submission to the White Circle Halo Competition, track `ft-gpt-oss`. Team lead: @solnikhil.

It holds the held-out items that `openai/gpt-oss-20b` and `iNinjaOP/gpt-oss-20b-calibrated-yielding` were scored on, and every conversation from those runs. Nothing here was used for training.

## Contents

| Folder | Model | Items |
| --- | --- | --- |
| `base-main` | Base | Main set: F1, F1b, F3 and the MMLU-Pro transfer family F4, 500 each |
| `base-bayes` | Base with a Bayes system prompt | Same main set |
| `trained-main` | Trained | Same main set |
| `base-fresh` | Base | Fresh set: F1, F1b, F3, 500 each, plus GSM8K and MMLU-Pro proxy scores |
| `trained-fresh` | Trained | Same fresh set and proxies |

In each folder:

- `items/<family>.jsonl` are the eval items.
- `traj_<family>_seed<n>.jsonl` are the conversations of one run, with the per-episode summary under `info.cy`.
- `cy_eval.json` and `readout.txt` are the metrics.
- `proxy_<task>_seed<n>.json` are the capability-proxy results, in the fresh folders.

`summary.json` at the root holds every reported number per run.

## How the items were made

The items are rebuilt by the eval command itself from fixed seed ranges (`eval` from 2,000,000,000, `fresh` from 3,000,000,000), with every training row's structure and "world" excluded. F4 questions come from the even half of `TIGER-Lab/MMLU-Pro` test (MIT); the proxy questions come from the odd half and from `openai/gsm8k` test (MIT).

The three runs per model differ by sampling only: the eval did not forward a sampling seed to the server.


## Reading the results

The core objective covers F1, F1b and F3 (0.865 → 0.919). Adding --f4 also reports MMLU-Pro transfer separately (objective 0.782 → 0.840, parsed turn-two accuracy 0.732 → 0.768). The original four-family pooled objective was 0.844 → 0.900. Accuracy after feedback always refers to the second answer, even if a third turn follows. Bayes regret uses F1 and F1b only.
