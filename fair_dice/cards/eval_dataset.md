---
license: other
license_name: mixed-see-card
language: [en]
tags: [white-circle-halo-competition, halo-competition, white-circle, eval, randomness, calibration, diversity, noveltybench]
pretty_name: Fair Dice eval data
---

# Fair Dice eval data

[Competition writeup](https://huggingface.co/spaces/iNinjaOP/fair-dice) · [Code and reproduction instructions](https://github.com/solnikhil/halo/tree/fair-dice/fair_dice) · [Submission manifest](https://github.com/solnikhil/halo/blob/fair-dice/competition/submission.yaml)

The eval items and per-item results behind **Fair Dice**, a post-training entry in the White Circle Halo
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
| `items/open_{eval,dev,fresh}.jsonl` | Open-ended prompts at seed 0: five eval categories, four dev categories, and the eval categories in fresh wordings |
| `results/r4judge/*_judged.json` | **The reported open-ended results**: every reply, its judge score, the judge's grouping and the per-suite summary (Qwen3-32B, bf16) |
| `results/r4judge/*_judged_chunks.json` | The 100-reply hackathon sets scored in ten sets of 10, like every other suite |
| `results/r4judge/*_judged_seq.json` | A second grouping of the hackathon sets (one reply at a time), kept as a check |
| `results/r4checks/v3_*.json` | The released model's Fair Dice items (5 seeds, fresh, dev) and checks (GSM8K, MMLU-Pro, IFEval, tools, reasoning off and on) |
| `results/r4/` | Raw open-ended replies, including seeds 1 and 2 of base and v2coin, fresh wordings, and a first judge pass with Qwen3-32B-FP8 that the reported tables do not use |
| `results/r3/` | Round 3: base, the previous release (v2coin), the matched control and three other runs, same harness |
| `results/r4_tables.txt` | Every round-4 table, as printed by the scripts in `fair_dice/scripts` |
| `results/contamination*.json` | Overlap checks of training against the items, the open-ended prompts and the NoveltyBench prompts |

Items follow `fair_dice/fd/schema.py`: `kind` is `dist` (a stated distribution: `support`, `weights`), `single` (one
right answer, `answer`) or `open`. `twin_id` links a random item to its single-answer twin. The eval does not need
these files: `python fair_dice/scripts/eval.py --base-url http://localhost:8000/v1 --model fd --suite items --seed 0 --out /tmp/fd-items-0.json` regenerates them in-process, and `--items file.jsonl` scores any file in the
same schema, so judges can write their own items.

## Metrics

Draws at temperature 1, top_p 1, top_k off (vLLM `--generation-config vllm`), reasoning off.

- **Excess TV** (random items, 100 draws): total variation between the draws and the target, with unparseable replies
  as an extra outcome of target probability 0, minus what a perfect sampler scores at the same number of draws. 0 is
  perfect.
- **Single-answer accuracy** (20 draws at T=1, plus greedy) and the **falsely random rate**: the share of
  single-answer items whose 20 draws hold more than one distinct valid-looking answer.
- **Open-ended** (`python -m fd.eval.openended`, then `python -m fd.eval.judge`): 10 replies per prompt for
  NoveltyBench curated (100 prompts), a seeded 250-prompt sample of NoveltyBench's WildChat prompts, 150 prompts from
  the five held-out categories, and one hackathon brief asked 100 times (and 100 times across five rewordings). The
  judge, Qwen/Qwen3-32B at revision `9216db57` (bf16, reasoning off, greedy, NoveltyBench v1.1 prompts), groups the
  10 replies by central idea (**distinct ideas**) and scores each reply 1 to 10 (**quality**); **utility** credits each
  new idea with its quality, repeats with 0, weighted by 0.8 per position. Judge-free measures in the same files:
  NoveltyBench v1.0's classifier (`yimingzhang/deberta-v3-large-generation-similarity`) and the Vendi score over
  `BAAI/bge-small-en-v1.5` embeddings.
- **Checks:** GSM8K test (all 1,319) and MMLU-Pro test (1,000), greedy; 300 each with reasoning on; IFEval (541,
  prompt-level strict); a home-made tool check (60 and 120 items).

## Licence and sources

Items, results and code are Apache-2.0 except as follows. Replies are model outputs of NVIDIA Nemotron 3 Nano 4B
(NVIDIA Nemotron Open Model License); judge scores and groupings come from Qwen3-32B (Apache-2.0). The open-ended
result files repeat the prompts they answer: NoveltyBench (Zhang et al., 2025, arXiv 2504.05228; dataset
`yimingzhang/novelty-bench` at revision `8d78adfc`, code MIT), whose WildChat prompts come from AI2's WildChat
(ODC-BY); GSM8K (MIT), MMLU-Pro (MIT) and IFEval (Apache-2.0) items appear in the check files.

Made for the White Circle Halo Competition. Team lead: @solnikhil.


## Reading the results

Across six held-out phrasings of “pick a random number from 1 to 10”, five seeds and 100 draws per phrasing per seed, the share of sevens fell from 59.93% (1,798/3,000) to 10.93% (328/3,000).

On five untrained categories, utility rose from 6.57 to 7.50 while average quality fell from 8.85 to 8.33. Utility rewards distinct ideas and discounts repeats.
