---
license: apache-2.0
language: [en]
tags: [halo-competition, white-circle, eval, randomness, calibration]
pretty_name: Fair Dice eval data
---

# Fair Dice eval data

The eval items and per-item results behind **Selective Fair Dice**, a post-training entry in the White Circle Halo
Competition (track `ft-nemotron`). Training data:
[iNinjaOP/fair-dice-train](https://huggingface.co/datasets/iNinjaOP/fair-dice-train). Model:
[iNinjaOP/nemotron-3-nano-4b-fair-dice](https://huggingface.co/iNinjaOP/nemotron-3-nano-4b-fair-dice).

## Files

| File | What |
| --- | --- |
| `items/eval_seed{0,1,2}.jsonl` | The eval split as scored with `--seed 0/1/2`: new templates, held-out parameter ranges, and two families never trained on (dice sums, shuffles) |
| `items/canonical.jsonl` | The everyday prompts (1-10, 1-100, d6, d20, fair coin, random letter, six wordings each, each with a single-answer twin), never trained on |
| `items/fresh_seed0.jsonl` | Fresh items: eval templates with new parameters from the fresh seed block |
| `items/dev.jsonl` | The dev split |
| `results/<model>_eval_<seed>.json` | Every item's draws summarised (counts, TV, floor, accuracy), for base, trained and the comparison run |
| `results/extra/*` | IFEval and the hackathon-idea test, with every reply |

Items follow `fair_dice/fd/schema.py`: `kind` is `dist` (a stated distribution: `support`, `weights`), `single` (one
right answer, `answer`) or `open`. `twin_id` links a random item to its single-answer twin. The eval does not need
these files: `python -m fd.eval --seed S` regenerates them in-process, and `--items file.jsonl` scores any file in the
same schema, so judges can write their own items.

## Metrics

Draws at temperature 1, top_p 1, top_k off (vLLM `--generation-config vllm`), reasoning off.

- **Excess TV** (random items, 100 draws): total variation between the draws and the target, with unparseable replies
  as an extra outcome of target probability 0, minus what a perfect sampler scores at the same number of draws. 0 is
  perfect.
- **Single-answer accuracy** (20 draws at T=1, plus greedy) and the **falsely random rate**: the share of
  single-answer items whose 20 draws hold more than one distinct valid-looking answer.
- **Regression:** GSM8K test and MMLU-Pro test, 300 items each per seed, greedy.

Made for the White Circle Halo Competition. Team lead: @solnikhil.
